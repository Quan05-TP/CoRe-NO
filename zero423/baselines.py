"""Compact benchmark adaptations for sparse-source/zero-interior episodes.

API: x[B,M,D] measured tokens with normalized coordinates in columns 0:2,
q[B,N,2] physical queries. Optional source-only ctx is a dict of x[B,S,M,D],
q[B,S,K,2], y[B,S,K,C]. Output [B,N,C]. No target labels enter forward().
See BASELINES.md for protocol differences from published implementations.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


def mlp(din, width, dout):
    return nn.Sequential(nn.Linear(din, width), nn.GELU(), nn.Linear(width, dout))


def heads(width):
    return math.gcd(width, 4)


def has_ctx(ctx):
    return ctx is not None and ctx["x"].shape[1] > 0


def fp32(x):
    return torch.autocast(device_type=x.device.type, enabled=False)


class Position(nn.Module):
    """Continuous coordinate encoding. Frequencies are in normalized domain units."""
    def __init__(self, width, bands=4):
        super().__init__()
        self.register_buffer("freq", torch.pi * torch.pow(2., torch.arange(bands)))
        self.proj = mlp(2 + 4 * bands, width, width)

    def forward(self, q):
        a = (q.unsqueeze(-1) * self.freq).flatten(-2)
        return self.proj(torch.cat((q, a.sin(), a.cos()), -1))


class Pool(nn.Module):
    """Permutation invariant pooling with independent gates per feature."""
    def __init__(self, din, width):
        super().__init__()
        self.enc = mlp(din, width, width)
        self.pos = Position(width)
        self.gate = nn.Linear(width, width)

    def forward(self, x):
        h = self.enc(x) + self.pos(x[..., :2])
        return (self.gate(h).softmax(-2) * h).sum(-2)


class Cross(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads(width), batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.ffn = mlp(width, width * 2, width)

    def forward(self, query, tokens):
        h = self.norm(query + self.attn(query, tokens, tokens, need_weights=False)[0])
        return h + self.ffn(h)


class DeepONet(nn.Module):
    def __init__(self, din, dout, w):
        super().__init__()
        self.branch = nn.Sequential(Pool(din, w), mlp(w, 2*w, w*dout))
        self.trunk = Position(w)
        self.bias = nn.Parameter(torch.zeros(dout))

    def forward(self, x, q, ctx=None):
        b = self.branch(x).reshape(x.shape[0], -1, self.bias.numel())
        return (self.trunk(q) @ b) / math.sqrt(b.size(1)) + self.bias


class MIMONet(nn.Module):
    """Point-set branches over feature groups with multiplicative fusion."""
    def __init__(self, din, dout, w):
        super().__init__()
        count = min(4, din - 2)
        self.groups = [len(g) for g in torch.arange(din-2).tensor_split(count)]
        self.branches = nn.ModuleList(
            nn.Sequential(Pool(2+n, w), mlp(w, w, w)) for n in self.groups)
        self.trunk = nn.Sequential(Position(w), nn.Linear(w, w*dout))
        self.bias = nn.Parameter(torch.zeros(dout))
        self.gain = nn.Parameter(torch.ones(dout))

    def forward(self, x, q, ctx=None):
        prod = 1.
        for vals, block in zip(x[..., 2:].split(self.groups, -1), self.branches):
            prod = prod * (1 + block(torch.cat((x[..., :2], vals), -1)).tanh())
        h = self.trunk(q).unflatten(-1, (self.bias.numel(), -1))
        return self.bias + self.gain * (h * prod[:, None, None]).sum(-1) / math.sqrt(prod.shape[-1])


def grid_xy(n, ref):
    t = torch.linspace(0, 1, n, device=ref.device, dtype=ref.dtype)
    y, x = torch.meshgrid(t, t, indexing="ij")
    return torch.stack((x, y), -1).reshape(1, n*n, 2)


def stencil(xy, n):
    """Four bilinear graph neighbors including boundary nodes."""
    g = xy.float().clamp(0, 1) * (n-1)
    lo = g.floor().long().clamp(max=n-2)
    base = lo[..., 1] * n + lo[..., 0]
    u, v = (g-lo).unbind(-1)
    ij = torch.stack((base, base+1, base+n, base+n+1), -1)
    w = torch.stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v), -1)
    return ij, w


def splat(x, n):
    """Sparse observations to grid with occupancy and pointwise averaging."""
    b, m, d = x.shape
    ij, weight = stencil(x[..., :2], n)
    values = torch.cat((x[..., 2:].float(), torch.ones_like(x[..., :1]).float()), -1)
    contribution = weight[..., None] * values[:, :, None]
    grid = contribution.new_zeros(b, n*n, d-1)
    grid.scatter_add_(1, ij.view(b, 4*m, 1).expand(-1, -1, d-1),
                      contribution.flatten(1, 2))
    density = grid[..., -1:]
    return torch.cat((grid[..., :-1] / density.clamp_min(1e-6), density.log1p()), -1)


def sample(g, q):
    with fp32(q):
        return F.grid_sample(g.float(), (q.float()*2-1).unsqueeze(2), mode="bilinear",
                             align_corners=True, padding_mode="border").squeeze(-1).transpose(1, 2)


def raster_side(x):
    # Allow a full 128^2 benchmark input without reducing resolution.
    size = max(32, math.ceil(math.sqrt(x.size(1))))
    return min(128, math.ceil(size / 8)*8)


class SpectralConv(nn.Module):
    def __init__(self, w, modes):
        super().__init__()
        self.kernel = nn.Parameter(torch.randn(2, modes, modes, w, w, 2) / math.sqrt(2*w))

    def forward(self, x):
        with fp32(x):
            spec = torch.fft.rfft2(x.float(), norm="ortho")
            out = torch.zeros_like(spec)
            k = torch.view_as_complex(self.kernel.float())
            modes = min(k.shape[1], spec.size(-2)//2, spec.size(-1))
            for i, rows in enumerate((slice(0, modes), slice(-modes, None))):
                out[:, :, rows, :modes] = torch.einsum(
                    "bixy,xyio->boxy", spec[:, :, rows, :modes], k[i, :modes, :modes])
            return torch.fft.irfft2(out, s=x.shape[-2:], norm="ortho")


class FourierStack(nn.Module):
    def __init__(self, w, modes=8, depth=3):
        super().__init__()
        self.spec = nn.ModuleList(SpectralConv(w, modes) for _ in range(depth))
        self.local = nn.ModuleList(nn.Conv2d(w, w, 1) for _ in range(depth))

    def forward(self, g):
        # Pad on the far sides to reduce wrap-around of nonperiodic inputs.
        k = max(2, g.shape[-1]//8)
        h = F.pad(g, (0, k, 0, k))
        for spectral, pointwise in zip(self.spec, self.local):
            h = F.gelu(spectral(h) + pointwise(h))
        return h[..., :-k, :-k]


class FNO(nn.Module):
    grid_size = None
    def __init__(self, din, dout, w):
        super().__init__()
        self.lift = nn.Linear(din+1, w)
        self.stack = FourierStack(w)
        self.out = mlp(w, w*2, dout)

    def forward(self, x, q, ctx=None):
        n = self.grid_size or raster_side(x)
        pos = grid_xy(n, x).expand(x.size(0), -1, -1)
        z = self.lift(torch.cat((pos, splat(x, n)), -1))
        h = self.stack(z.transpose(1, 2).unflatten(-1, (n, n)))
        return self.out(sample(h, q))


class BandBlock(nn.Module):
    """CNO-style lift -> oversample -> nonlinearity -> anti-aliased restriction."""
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, padding_mode="replicate")
        self.norm = nn.GroupNorm(math.gcd(4, cout), cout)

    def forward(self, x, n):
        h = self.norm(self.conv(x))
        with fp32(h):
            g = F.interpolate(h.float(), size=(2*n, 2*n), mode="bicubic", align_corners=False,
                              antialias=True)
            return F.interpolate(F.leaky_relu(g, .1), size=(n, n), mode="bicubic",
                                 align_corners=False, antialias=True)


class CNO(nn.Module):
    grid_size = None
    def __init__(self, din, dout, w):
        super().__init__()
        self.lift = BandBlock(din+1, w)
        self.down1 = BandBlock(w, 2*w)
        self.down2 = BandBlock(2*w, 2*w)
        self.res = BandBlock(2*w, 2*w)
        self.up1 = BandBlock(2*w, 2*w)
        self.up2 = BandBlock(4*w, w)
        self.project = nn.Conv2d(2*w, dout, 1)

    def forward(self, x, q, ctx=None):
        n = self.grid_size or raster_side(x)
        pos = grid_xy(n, x).expand(x.size(0), -1, -1)
        h = torch.cat((pos, splat(x, n)), -1).transpose(1, 2).unflatten(-1, (n, n))
        a = self.lift(h, n)
        b = self.down1(a, n//2)
        c = self.down2(b, n//4)
        c = c + self.res(c, n//4)
        d = self.up1(c, n//2)
        e = self.up2(torch.cat((b, d), 1), n)
        return sample(self.project(torch.cat((a, e), 1)), q)


class GINO(nn.Module):
    grid_size = None
    """Learned local graph integral in both directions around a latent FNO."""
    def __init__(self, din, dout, w):
        super().__init__()
        self.encode = mlp(din, w, w)
        self.pos = Position(w)
        self.k1 = mlp(2, w, w)
        self.k2 = mlp(2, w, w)
        self.stack = FourierStack(w)
        self.readout = mlp(w, w, dout)

    def forward(self, x, q, ctx=None):
        b, m, _ = x.shape
        n = self.grid_size or raster_side(x)
        pos = grid_xy(n, x)
        edges, weight = stencil(x[..., :2], n)
        delta = (pos[0, edges] - x[:, :, None, :2]) * (n-1)
        msgs = (1+self.k1(delta)) * self.encode(x)[:, :, None] * weight[..., None]
        grid = self.pos(pos).expand(b, -1, -1)
        incoming = msgs.new_zeros(grid.shape)
        incoming.scatter_add_(1, edges.reshape(b, 4*m, 1).expand(-1, -1, grid.size(-1)),
                              msgs.flatten(1, 2))
        mass = weight.new_zeros(b, n*n).scatter_add_(1, edges.flatten(1), weight.flatten(1))
        z = grid + incoming / mass.unsqueeze(-1).clamp_min(1e-5)
        z = self.stack(z.transpose(1, 2).unflatten(-1, (n, n))).flatten(2).transpose(1, 2)
        nbr, wt = stencil(q, n)
        off = (q[:, :, None] - pos[0, nbr]) * (n-1)
        vertices = z[torch.arange(b, device=x.device)[:, None, None], nbr]
        values = (vertices * (1+self.k2(off)) * wt[..., None]).sum(2)
        return self.readout(values)


def nearest(xy, points):
    """Nearest observation indices. Bound temporary memory on large lattices."""
    with torch.no_grad(), fp32(xy):
        size = max(1, min(2048, 4_000_000//(points.size(0)*points.size(1))))
        return torch.cat([torch.cdist(chunk.float(), points.float()).argmin(-1)
                          for chunk in xy.split(size, 1)], dim=1)


class VoronoiCNN(nn.Module):
    grid_size = 128
    def __init__(self, din, dout, w):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(din+3, w, 5, padding=2), nn.GELU(),
            nn.Conv2d(w, w, 5, padding=2), nn.GELU(),
            nn.Conv2d(w, w, 5, padding=4, dilation=2), nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
            nn.Conv2d(w, dout, 1))

    def forward(self, x, q, ctx=None):
        n = self.grid_size
        grid = grid_xy(n, x).expand(x.size(0), -1, -1)
        idx = nearest(grid, x[..., :2])
        near = x.gather(1, idx[..., None].expand(-1, -1, x.size(-1)))
        mass = splat(x, n)[..., -1:]
        z = torch.cat((near[..., 2:], near[..., :2]-grid, grid, mass), -1)
        return sample(self.net(z.transpose(1, 2).unflatten(-1, (n, n))), q)


class GeometryFNO(nn.Module):
    """Airfoil-specific Cartesian adapter. The wall field is observed input only."""
    def __init__(self, din, dout, w):
        super().__init__()
        self.stack = FourierStack(w)
        self.lift = mlp(din+5, w, w)
        self.out = mlp(w, w, dout)
        self.wall_velocity = nn.Parameter(torch.zeros(2)) if din>=9 and dout>=2 else 0.

    def forward(self, x, q, ctx=None):
        n = max(48, raster_side(x))
        grid = grid_xy(n, x).expand(x.size(0), -1, -1)
        if x.size(-1) >= 9:
            # wall mask, inflow[2], normals[2], tap mask, pressure
            valid = x[..., 2] > .5
            valid = valid | ~valid.any(dim=1, keepdim=True)
            # Native AirfRANS may include the full volume mesh. Keep only
            # actual wall tokens before computing nearest-surface distances.
            if x.size(1) > 2048:
                x = nn.utils.rnn.pad_sequence(
                    [row[mask] for row,mask in zip(x,valid)], batch_first=True)
                valid = x[..., 2]>.5
                valid = valid | ~valid.any(1,keepdim=True)
            wall = x[..., :2].masked_fill(~valid[..., None], 4.)
        else:
            wall = x[..., :2]
        idx = nearest(grid, wall)
        near = x.gather(1, idx[..., None].expand(-1, -1, x.size(-1)))
        offset = grid - near[..., :2]
        dist = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
        norm = near[..., 5:7] if x.size(-1)>=9 else torch.zeros_like(offset)
        signed = (offset*norm).sum(-1, keepdim=True)
        z = self.lift(torch.cat((grid, near[..., 2:], offset, signed, dist, torch.exp(-50*dist)), -1))
        h = self.stack(z.transpose(1, 2).unflatten(-1, (n, n)))
        out = self.out(sample(h, q))
        if x.size(-1)>=9 and out.size(-1)>=2:
            # Wall-limit velocity is uniform. Learn its transformed offset when
            # working in normalized output coordinates.
            damp = (sample(dist.transpose(1, 2).unflatten(-1, (n, n)), q)*100).tanh()
            zero = self.wall_velocity
            out = torch.cat((zero + damp*(out[..., :2]-zero), out[..., 2:]), -1)
        return out


class SliceBlock(nn.Module):
    """Differentiable slicing -> physics token attention -> deslicing."""
    def __init__(self, w, slices):
        super().__init__()
        self.norm = nn.LayerNorm(w)
        self.assign = nn.Linear(w, slices)
        self.temp = nn.Parameter(torch.tensor(-.5))
        self.value = nn.Linear(w, w)
        self.attn = Cross(w)
        self.ff = nn.Sequential(nn.LayerNorm(w), mlp(w, 2*w, w))

    def forward(self, x):
        h = self.norm(x)
        gate = (self.assign(h)/(F.softplus(self.temp)+.05)).softmax(-1)
        normalized = gate / gate.sum(1, keepdim=True).clamp_min(1e-6)
        tokens = normalized.transpose(1, 2) @ self.value(h)
        tokens = self.attn(tokens, tokens)
        h = x + gate @ tokens
        return h + self.ff(h), tokens


class Transolver(nn.Module):
    def __init__(self, din, dout, w):
        super().__init__()
        self.enc = mlp(din, w, w)
        self.pos = Position(w)
        self.blocks = nn.ModuleList(SliceBlock(w, max(8, w//2)) for _ in range(3))
        self.read = Cross(w)
        self.out = mlp(w, w, dout)

    def forward(self, x, q, ctx=None):
        h = self.enc(x) + self.pos(x[..., :2])
        for block in self.blocks:
            h, tokens = block(h)
        # Include desliced features from the last block in the memory.
        memory = torch.cat((tokens, h.mean(1, keepdim=True)), 1)
        return self.out(self.read(self.pos(q), memory))


class Senseiver(nn.Module):
    def __init__(self, din, dout, w):
        super().__init__()
        self.pos = Position(w)
        self.enc = mlp(din, w, w)
        self.latent = nn.Parameter(torch.randn(1, 32, w)/math.sqrt(w))
        self.ingest = Cross(w)
        self.blocks = nn.ModuleList(Cross(w) for _ in range(2))
        self.query = Cross(w)
        self.read = mlp(w, w, dout)

    def forward(self, x, q, ctx=None):
        obs = self.enc(x) + self.pos(x[..., :2])
        z = self.ingest(self.latent.expand(x.size(0), -1, -1), obs)
        for layer in self.blocks:
            z = layer(z, z)
        return self.read(self.query(self.pos(q), z))


def ridge(h, y, penalty):
    with fp32(h):
        h, y = h.float(), y.float()
        T = h.transpose(-1, -2)
        eye = torch.eye(h.size(-1), device=h.device)
        gram = T @ h + penalty*eye
        chol = torch.linalg.cholesky(gram)
        return torch.cholesky_solve(T @ y, chol), chol


class BasisToBasis(nn.Module):
    """Learn the input and output dictionaries; solve regularized coefficients."""
    def __init__(self, din, dout, w):
        super().__init__()
        self.r = max(4, w//4)
        self.dout = dout
        self.psi = Position(self.r)
        self.phi = Position(self.r)
        self.enc = mlp((din-2)*self.r, w, w)
        self.transfer = mlp(w, w, self.r*dout)
        self.log_scale = nn.Parameter(torch.zeros(()))

    def coefficients(self, x):
        c, _ = ridge(self.psi(x[..., :2]), x[..., 2:], .01)
        return self.enc(c.flatten(-2))

    def project(self, z):
        return self.transfer(z).unflatten(-1, (self.r, self.dout))

    def forward(self, x, q, ctx=None):
        z = self.coefficients(x)
        coeff = self.project(z)
        if has_ctx(ctx):
            sx = self.coefficients(ctx["x"])
            true, _ = ridge(self.phi(ctx["q"]), ctx["y"], .01)
            similarity = -(sx-z[:, None]).square().mean(-1) / F.softplus(self.log_scale)
            correction = (true-self.project(sx))*similarity.softmax(1)[..., None, None]
            coeff = coeff + correction.sum(1)
        return self.phi(q) @ coeff


class DeepKernel(nn.Module):
    """Conditional GP with a learnable finite-rank kernel and measurement noise."""
    def __init__(self, din, dout, w):
        super().__init__()
        self.pool = Pool(din, w)
        self.pos = Position(w)
        self.map = mlp(2*w, w, w)
        self.mean = nn.Linear(w, dout)
        self.factor = nn.Linear(w, w)
        self.lognoise = nn.Parameter(torch.tensor(-2.))

    def basis(self, x, q, footprint=None):
        # Optional quadrature points per observation [B,(S),N,J,2]. Equal
        # weights represent an area average, not independent GP measurements.
        coord = q if footprint is None else footprint.flatten(-3,-2)
        z = self.pool(x).unsqueeze(-2).expand(*coord.shape[:-1], -1)
        h = self.map(torch.cat((z, self.pos(coord)), -1))
        if footprint is not None:
            h = h.unflatten(-2, footprint.shape[-3:-1]).mean(-2)
        f = self.factor(h)
        return self.mean(h), f / math.sqrt(f.size(-1))

    def distribution(self, x, q, ctx=None):
        mean, h = self.basis(x, q)
        noise = F.softplus(self.lognoise).square()+1e-3
        if not has_ctx(ctx):
            return mean, h.float().square().sum(-1) + noise
        m, f = self.basis(ctx["x"], ctx["q"], ctx.get("footprint"))
        coef, chol = ridge(f.flatten(1, 2), (ctx["y"]-m).flatten(1, 2), noise)
        with fp32(x):
            p = torch.linalg.solve_triangular(chol, h.float().transpose(1, 2), upper=False)
            var = noise * (1+p.square().sum(1))
            return mean + h.float() @ coef, var

    def forward(self, x, q, ctx=None):
        return self.distribution(x, q, ctx)[0]

    def loss(self, x, q, ctx, y):
        mean, var = self.distribution(x, q, ctx)
        return F.gaussian_nll_loss(mean.float(), y.float(), var[..., None])


class ICON(nn.Module):
    """Paired operator prompts. Pool each example before query cross-attention."""
    def __init__(self, din, dout, w):
        super().__init__()
        self.input = Pool(din, w)
        self.output = Pool(dout+2, w)
        self.merge = mlp(2*w, 2*w, w)
        self.cross = Cross(w)
        self.mix = Cross(w)
        self.query = Position(w)
        self.read = mlp(w, w, dout)
        self.tag = nn.Parameter(torch.randn(w)/math.sqrt(w))

    def forward(self, x, q, ctx=None):
        inp = self.input(x)
        tokens = (inp+self.tag).unsqueeze(1)
        if has_ctx(ctx):
            src = self.input(ctx["x"])
            tgt = self.output(torch.cat((ctx["q"], ctx["y"]), -1))
            pairs = self.merge(torch.cat((src, tgt), -1))
            tokens = torch.cat((tokens, pairs), 1)
        tokens = self.mix(tokens, tokens)
        return self.read(self.cross(self.query(q)+inp[:, None], tokens))


class NeuralProcess(nn.Module):
    """Attentive conditional neural process with one latent per field."""
    def __init__(self, din, dout, w):
        super().__init__()
        self.driver = Pool(din, w)
        self.pair = Pool(dout+2, w)
        self.condition = Cross(w)
        self.pos = Position(w)
        self.prior = mlp(w, w, 2*w)
        self.posterior = mlp(2*w, w, 2*w)
        self.decode = mlp(3*w, 2*w, 2*dout)

    def context(self, x, ctx):
        h = self.driver(x).unsqueeze(1)
        if has_ctx(ctx):
            ex = self.driver(ctx["x"]) + self.pair(torch.cat((ctx["q"],ctx["y"]), -1))
            return self.condition(h, torch.cat((h, ex), 1)).squeeze(1)
        return self.condition(h, h).squeeze(1)

    @staticmethod
    def normal(parameters):
        m, log_std = parameters.float().chunk(2, -1)
        return torch.distributions.Normal(m, F.softplus(log_std)+.03)

    def decode_at(self, h, q, latent):
        z = torch.cat((h, latent), -1)[:, None].expand(-1,q.size(1),-1)
        return self.normal(self.decode(torch.cat((self.pos(q),z), -1)))

    def forward(self, x, q, ctx=None):
        h = self.context(x, ctx)
        prior = self.normal(self.prior(h))
        return self.decode_at(h, q, prior.mean).mean

    def loss(self, x, q, ctx, y):
        h = self.context(x, ctx)
        z = self.pair(torch.cat((q, y), -1))
        post = self.normal(self.posterior(torch.cat((h,z), -1)))
        prior = self.normal(self.prior(h))
        recon = -self.decode_at(h, q, post.rsample()).log_prob(y).mean()
        kl = torch.distributions.kl_divergence(post, prior).sum(-1)
        return recon + kl.mean() / (q.size(1)*y.size(2))


class LatentAR(nn.Module):
    """Autoregressive latent slots for stationary, partially observed inputs."""
    def __init__(self, din, dout, w):
        super().__init__()
        self.enc = mlp(din, w, w)
        self.slots = nn.Parameter(torch.randn(1, 8, w)/math.sqrt(w))
        self.ingest = Cross(w)
        self.recur = nn.GRUCell(2*w, w)
        self.head = mlp(w, w, w)
        self.pos = Position(w)
        self.attn = Cross(w)
        self.decode = nn.Linear(w, dout)

    def forward(self, x, q, ctx=None):
        obs = self.enc(x) + self.pos(x[..., :2])
        slots = self.ingest(self.slots.expand(x.size(0),-1,-1), obs)
        h = slots.mean(1)
        prev = torch.zeros_like(h)
        output = []
        for s in slots.unbind(1):
            h = self.recur(torch.cat((s,prev), -1), h)
            prev = self.head(h)
            output.append(prev)
        z = self.attn(self.pos(q), torch.stack(output, dim=1))
        return self.decode(z)


class ConditionalFlow(nn.Module):
    """Flow matching from a spatially correlated random Fourier prior."""
    def __init__(self, din, dout, w):
        super().__init__()
        self.pool = Pool(din, w)
        self.pos = Position(w)
        self.cross = Cross(w)
        self.obs = mlp(din, w, w)
        self.drift = nn.Sequential(nn.Linear(2*w+dout+3, 2*w), nn.SiLU(),
                                   nn.Linear(2*w, w), nn.SiLU(), nn.Linear(w, dout))
        self.dout = dout
        self.register_buffer("freq", torch.randn(2,16)*6.)
        # Fixed antithetic seeds give reproducible scores under query chunking.
        self.register_buffer("eval_weights", torch.randn(2,32,dout))
        self.steps = 8

    def features(self, x, q):
        h = self.cross(self.pos(q), self.obs(x))
        z = self.pool(x)[:,None].expand(-1,q.size(1),-1)
        return torch.cat((h, z), -1)

    def noise_features(self, q):
        a = q @ self.freq
        return torch.cat((a.cos(),a.sin()),-1) / 4.

    def velocity(self, h, state, t):
        phase = torch.cat((t,t.sin(),t.cos()), -1).expand(*state.shape[:-1],-1)
        return self.drift(torch.cat((h, state, phase),-1))

    def loss(self, x, q, ctx, y):
        h = self.features(x,q)
        noise = self.noise_features(q) @ torch.randn(x.size(0),32,self.dout,device=x.device)
        t = torch.rand(x.size(0),1,1,device=x.device)
        return F.mse_loss(self.velocity(h, t*y+(1-t)*noise, t).float(), (y-noise).float())

    def samples(self, x, q):
        h = self.features(x,q)
        basis = self.noise_features(q)
        out = []
        for coeff in torch.cat((self.eval_weights, -self.eval_weights),0):
            state = basis @ coeff
            for k in range(self.steps):
                t = x.new_full((1,1,1), k/self.steps)
                state = state + self.velocity(h, state, t)/self.steps
            out.append(state)
        return torch.stack(out)

    def forward(self, x, q, ctx=None):
        return self.samples(x, q).mean(0)


def depth_lookup(profile,q):
    """Linear interpolation on the common z/(z+10) vertical coordinate."""
    t = q[..., 1].clamp(0, 1)*(profile.size(-1)-1)
    a = t.long().clamp(max=profile.size(-1)-2)
    coord = a[:, None].expand(-1,profile.size(1),-1)
    vals = torch.lerp(profile.gather(2,coord), profile.gather(2,coord+1), (t-a)[:,None].to(profile.dtype))
    return vals.transpose(1,2)


class LakeLSTM(nn.Module):
    """Positive diffusive mixing and exogenous forcing on a vertical chain."""
    def __init__(self,din,dout,w):
        super().__init__()
        self.lstm = nn.LSTM(din,w,batch_first=True)
        self.read = nn.Linear(w, 3*dout*32)
        self.dout = dout

    def forward(self,x,q,ctx=None):
        with fp32(x):
            h,_ = self.lstm(x.float())
        raw = self.read(h[:,-1]).reshape(x.size(0),3,self.dout,32).float()
        background,source,mix = raw.unbind(1)
        # Symmetric diffusion with an explicit step size below the 1D CFL limit.
        fluid = background + source
        flux = .45*mix[...,:-1].sigmoid()*fluid.diff(dim=-1)
        fluid = fluid + F.pad(flux,(0,1))-F.pad(flux,(1,0))
        return depth_lookup(fluid,q)


class ScreenedLake(nn.Module):
    """Dual flux-prior screened H(div) correction on a uniform 32-node chain."""
    def __init__(self,din,dout,w):
        super().__init__()
        self.encoder = Transolver(din,6*dout,w)
        self.dout = dout
        eye = torch.eye(32)
        self.register_buffer("D",eye[1:]-eye[:-1])
        z = torch.linspace(0,1,32)
        self.register_buffer("depth",torch.stack((z*0+.5,z),-1)[None])

    def forward(self,x,q,ctx=None):
        b = x.size(0)
        h = self.encoder(x,self.depth.expand(b,-1,-1))
        with fp32(x):
            base,r,sig,du,mob,j = h.float().transpose(1,2).reshape(b,6,self.dout,32).unbind(1)
            sig,du = F.softplus(sig)+.01,F.softplus(du)+.01
            lam = du/(du+sig)
            se = (F.softplus(mob[...,:-1])+.01)/32
            j0 = j[...,:-1]/32
            rhs = lam*r/32-j0@self.D
            matrix = torch.diag_embed(lam*sig/32)+self.D.T@(se[...,None]*self.D)
            psi = torch.linalg.solve(matrix,rhs[...,None]).squeeze(-1)
            flux = j0+se*psi.diff(dim=-1)
            result = base+32*(flux@self.D)
        return depth_lookup(result,q)


BASELINES = {
    "DK":DeepKernel, "MIMO":MIMONet, "G":GINO, "F":FNO, "C":CNO, "T":Transolver,
    "D":DeepONet, "NP":NeuralProcess, "LANO":LatentAR, "B":BasisToBasis,
    "GF":GeometryFNO, "SE":Senseiver, "V":VoronoiCNN, "ICON":ICON,
    "CF":ConditionalFlow, "PG":LakeLSTM, "CORE":ScreenedLake,
}


def build_baseline(method,din,dout,width=64):
    """Build an adapted network. Unknown identifiers are always an error."""
    if method not in BASELINES:
        raise ValueError(f"Unknown neural baseline {method!r}")
    if din < 3 or dout < 1 or width < 4:
        raise ValueError("Expected coordinates + features, positive output dimension, width >= 4")
    return BASELINES[method](din,dout,width)
