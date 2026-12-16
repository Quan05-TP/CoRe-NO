"""Torch adaptations for irregular exterior measurements and sparse interior queries.

All sets of requested coordinates are read-only: splitting a field into
several query batches must never change a point's prediction.
"""
import torch
from torch import nn
from torch.nn import functional as F

from zero423 import baselines as legacy


# xy, six known control slots, sensor flag, read flag, values, history mask,
# support summary and channel semantics. No unobserved data enter a token.
DIN = 2 + 6 + 2 + 32 + 32 + 32 + 4


def readings(b):
    valid = b["mask"].bool().unsqueeze(-1) & b["tm"].bool().unsqueeze(1)
    return b["sy"].masked_fill(~valid, 0), valid


def tokens(b, use_readings=True):
    x, sx = b["x"], b["sx"]
    B, n = x.shape[:2]
    k = sx.size(1)
    y, _ = readings(b)
    obs = b["mask"].to(x.dtype)
    if not use_readings:
        obs, y = torch.zeros_like(obs), torch.zeros_like(y)
    drivers = F.pad(torch.cat((x[..., :2], torch.asinh(x[..., 2:])), -1), (0, 34))
    sensors = torch.cat((F.pad(sx, (0, 6)), x.new_ones(B, k, 1), obs[..., None], y), -1)
    ctx = torch.cat((b["tm"].float(), b["ctx"], b["cm"].float()), -1)
    z = torch.cat((drivers, sensors), 1)
    return torch.cat((z, ctx[:, None].expand(-1, n+k, -1)), -1)


def compact(b):
    """Drop padded tokens; only the geometry varies in length, not sensor layouts."""
    for i in range(len(b["x"])):
        d = {key: val[i:i+1] if torch.is_tensor(val) else val for key, val in b.items()}
        d["x"] = d["x"][:, d["xm"][0].bool()]
        d["xm"] = torch.ones_like(d["x"][..., 0], dtype=torch.bool)
        yield d


class Packed(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, b):
        if b["xm"].all():
            return self.net(b)
        rows = [self.net(row) for row in compact(b)]
        out = {k: torch.cat([row[k] for row in rows]) if rows[0][k].ndim
               else torch.stack([row[k] for row in rows]).mean() for k in rows[0] if k != "nll"}
        if "nll" in rows[0]:
            out["nll"] = lambda y: torch.stack([r["nll"](y[i:i+1]) for i, r in enumerate(rows)]).mean()
        return out


def _nll(b, mu, diag, factors=None):
    """Masked conditional Gaussian log score, O(rank³ + Q*rank²)."""
    def evaluate(y):
        with torch.autocast(device_type=y.device.type, enabled=False):
            valid = (b["cm"][:, None].bool() & (b["w"][..., None] > 0))
            # Keep the likelihood and its adjoint in double precision. Even
            # finite residuals can overflow when squared before normalization.
            diag64 = diag.double()
            inv = (valid/diag64).flatten(1)
            r = (y.double() - mu.double()).masked_fill(~valid, 0).flatten(1)
            n = valid.sum((1, 2)).clamp_min(1)
            score = (diag64.log()*valid).sum((1, 2))
            if factors is not None:
                a = factors.double()
                h = a.mT * inv[:, None]
                L = torch.linalg.cholesky(torch.eye(h.size(1), device=h.device, dtype=h.dtype) + h @ a)
                # Woodbury quadratic as a sum of squares at the posterior
                # mode. Avoid subtracting two large, nearly equal quantities.
                mode = torch.cholesky_solve(h @ r.unsqueeze(-1), L)
                r = r - (a @ mode).squeeze(-1)
                score = score + mode.square().sum((1, 2)) + 2*L.diagonal(dim1=-2, dim2=-1).log().sum(1)
            score = score + (r.square()*inv).sum(1)
            return .5*(score/n + 1.8378770664093453).mean()
    return evaluate


class SparseOperator(nn.Module):
    """Share the 423 study's implementations, with occupancy-aware tokenization."""
    def __init__(self, name):
        super().__init__()
        widths = dict(DeepONet=320, MIMONet=224, FNO=56, CNO=80, GINO=56,
                      Transolver=160)
        self.net = getattr(legacy, name)(DIN, 4, widths[name])

    def forward(self, b):
        return {"mean": self.net(tokens(b), b["q"])}


class TNP(nn.Module):
    """Non-autoregressive Transformer neural process with diagonal likelihood."""
    def __init__(self, w=160):
        super().__init__()
        self.inp = legacy.mlp(DIN, w, w)
        self.pos = legacy.Position(w)
        self.encode = nn.ModuleList(legacy.Cross(w) for _ in range(4))
        self.decode = nn.ModuleList(legacy.Cross(w) for _ in range(2))
        self.out = legacy.mlp(w, w, 8)

    def forward(self, b):
        z = tokens(b)
        c = self.inp(z) + self.pos(z[..., :2])
        q = self.pos(b["q"])
        for layer in self.encode:
            c = layer(c, c)
        for layer in self.decode:
            q = layer(q, c)
        mu, raw = self.out(q).chunk(2, -1)
        var = F.softplus(raw.float()) + 1e-4
        return {"mean": mu, "var": var, "nll": _nll(b, mu, var)}


def _gather(nodes, idx):
    return nodes[torch.arange(len(nodes), device=nodes.device)[:, None, None], idx]


def _neighbours(src, dst, ks):
    with torch.autocast(device_type=src.device.type, enabled=False):
        d = torch.cdist(dst.float(), src.float())
        idx = d.topk(min(max(ks), src.size(1)), largest=False).indices
        # Union of fine and dilated neighbours.
        idx = idx[..., [i-1 for i in ks if i <= idx.size(-1)]]
        offset = _gather(src, idx) - dst.unsqueeze(-2)
        rel = torch.cat((offset, offset.norm(dim=-1, keepdim=True)), -1)
    return idx, rel


class Interaction(nn.Module):
    """Residual node and edge updates in the mesh processor."""
    def __init__(self, w):
        super().__init__()
        self.edge = nn.Sequential(legacy.mlp(3*w, w, w), nn.LayerNorm(w))
        self.node = nn.Sequential(legacy.mlp(2*w, w, w), nn.LayerNorm(w))

    def forward(self, x, edge, idx):
        left = _gather(x, idx)
        e = self.edge(torch.cat((left, x.unsqueeze(-2).expand_as(left), edge), -1))
        return x + self.node(torch.cat((x, e.mean(2)), -1)), edge + e


class GraphIntegral(nn.Module):
    """Local bipartite integration between physical points and regional nodes."""
    def __init__(self, w):
        super().__init__()
        self.k = legacy.mlp(3, w, w)
        self.values = nn.Linear(w, w)
        self.mix = nn.Sequential(legacy.mlp(2*w, w, w), nn.LayerNorm(w))

    def forward(self, nodes, source, queries, dest):
        ids, dr = _neighbours(source, dest, range(1, 9))
        weights = self.k(dr).softmax(-2)
        z = (weights * _gather(self.values(nodes), ids)).sum(-2)
        return queries + self.mix(torch.cat((z, queries), -1))


class ExteriorGraph(nn.Module):
    """MGN history or learned boundary extension + GAOT/RIGNO-style processor.

    The auxiliary graph is independent of supervision/query locations.
    """
    def __init__(self, name, w=128):
        super().__init__()
        self.name = name
        self.pos = legacy.Position(w)
        self.inp = legacy.mlp(DIN, w, w)
        self.extend = nn.ModuleList()
        if name == "MGN_history":
            self.history = nn.GRU(2, w, batch_first=True)
        else:
            self.extend.extend(legacy.Cross(w) for _ in range(2))
            self.encode = GraphIntegral(w)
        if name == "XGAOT":
            self.blocks = nn.ModuleList(legacy.Cross(w) for _ in range(6))
        else:
            self.edge = legacy.mlp(3, w, w)
            self.blocks = nn.ModuleList(Interaction(w) for _ in range(8))
        self.decode = GraphIntegral(w)
        self.out = legacy.mlp(w, 2*w, 4)

    def forward(self, b):
        x, q = tokens(b), b["q"]
        obs = self.inp(x) + self.pos(x[..., :2])
        B = len(x)
        grid = legacy.grid_xy(12, x).expand(B, -1, -1)
        if self.name == "MGN_history":
            k = b["sx"].size(1)
            if k:
                y, valid = readings(b)
                seq = torch.stack((y, valid.float()), -1).flatten(0, 1)
                h = self.history(seq)[1].reshape(B, k, -1)
                obs = torch.cat((obs[:, :-k], obs[:, -k:] + h), 1)
            points = torch.cat((grid, x[..., :2]), 1)
            nodes = torch.cat((self.pos(grid), obs), 1)
        else:
            # Learned boundary pseudo-extension followed by a separate backbone.
            # Includes the boundary points to avoid erasing narrow features.
            domain = torch.cat((grid, x[..., :2]), 1)
            latent = self.pos(domain)
            for layer in self.extend:
                latent = layer(latent, obs)
            points = grid
            nodes = self.encode(latent, domain, self.pos(points), points)
        if self.name == "XGAOT":
            for layer in self.blocks:
                nodes = layer(nodes, nodes)
        else:
            ids, dr = _neighbours(points, points, (2, 3, 4, 5, 6, 7, 8, 9, 17, 33, 65))
            e = self.edge(dr)
            for layer in self.blocks:
                nodes, e = layer(nodes, e, ids)
        return {"mean": self.out(self.decode(nodes, points, self.pos(q), q))}


class LearnedCondensation(nn.Module):
    """Assemble learned SPD elements, statically condense private coordinates,
    solve the shared skeleton, reconstruct local interiors, decode normally.
    No query-specific retained directions, sensor model, or recursive merging.
    """
    def __init__(self, w=224, n=5, d=4):
        super().__init__()
        self.n, self.d = n, d
        self.pos = legacy.Position(w)
        self.enc = legacy.mlp(DIN, w, w)
        self.extend = nn.ModuleList(legacy.Cross(w) for _ in range(2))
        self.local = legacy.mlp(w, w, 5*d*(5*d+1))
        self.dec = legacy.mlp(2*w+2*d, w, 4)
        j, i = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        base = (i+(n+1)*j).flatten()
        vertices = torch.stack([base, base+1, base+n+1, base+n+2], -1)
        idx = (vertices[..., None]*d + torch.arange(d)).flatten(1)
        self.size = (n+1)**2*d
        self.register_buffer("idx", idx)
        self.register_buffer("flat", (idx[..., None]*self.size + idx[:, None]).flatten())
        self.register_buffer("centers", (torch.stack([i, j], -1).reshape(1, -1, 2)+.5)/n)

    def forward(self, b):
        x, q = tokens(b), b["q"]
        obs = self.enc(x) + self.pos(x[..., :2])
        B, n, d = len(x), self.n, self.d
        z = self.pos(self.centers.expand(B, -1, -1))
        for block in self.extend:
            z = block(z, obs)
        raw = self.local(z).view(B, n*n, 5*d, 5*d+1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            f, L = raw.float()[..., -1:], raw.float()[..., :-1]
            A = (L @ L.mT)/(5*d) + .1*torch.eye(5*d, device=x.device)
            a, c, h = A[..., :-d, :-d], A[..., -d:, :-d], A[..., -d:, -d:]
            r = torch.linalg.solve(h, torch.cat((c, f[..., -d:, :]), -1))
            s, g = a - c.mT @ r[..., :-1], f[..., :-d, :] - c.mT @ r[..., -1:]
            lhs = A.new_zeros(B, self.size**2).scatter_add(
                1, self.flat[None].expand(B, -1), s.flatten(1)).view(B, self.size, self.size)
            rhs = A.new_zeros(B, self.size).scatter_add(
                1, self.idx.reshape(1, -1).expand(B, -1), g.flatten(1))
            u = torch.linalg.solve(lhs, rhs.unsqueeze(-1)).squeeze(-1)
            hidden = r[..., -1] - (r[..., :-1] @ u[:, self.idx].unsqueeze(-1)).squeeze(-1)
            v = legacy.sample(u.view(B, n+1, n+1, d).permute(0, 3, 1, 2), q)
            i, j = (q*n).long().clamp(0, n-1).unbind(-1)
            ix = j*n+i
            latent = torch.cat((hidden, z.float()), -1)
            local = latent.gather(1, ix[..., None].expand(-1, -1, latent.size(-1)))
        return {"mean": self.dec(torch.cat((self.pos(q), local, v), -1))}


class GlobalGaussian(nn.Module):
    """Low-rank global observation/query Gaussian process conditioned analytically.

    Factors receive gradients of posterior query risk through the solve.  The
    entire drive *and candidate geometry* are known before any y is observed.
    Outputs are whitened by the source split so noise variances share units.
    """
    def __init__(self, w=192, rank=32):
        super().__init__()
        self.rank = rank
        self.pos = legacy.Position(w)
        self.enc = legacy.mlp(DIN, w, w)
        self.mix = nn.ModuleList(legacy.Cross(w) for _ in range(2))
        self.reader = legacy.Cross(w)
        self.query = legacy.mlp(w, w, 4*(2+rank))
        self.sensor = legacy.mlp(w, w, 32*(2+rank))

    def _dist(self, x, width):
        a = x.float().unflatten(-1, (width, self.rank+2))
        return a[..., 0], F.softplus(a[..., 1])+1e-3, a[..., 2:]/self.rank**.5

    def forward(self, b):
        B, k = b["sx"].shape[:2]
        z = tokens(b, use_readings=False)
        h = self.enc(z) + self.pos(z[..., :2])
        for layer in self.mix:
            h = layer(h, h)
        out = self.reader(self.pos(b["q"]), h)
        u, d, A = self._dist(self.query(out), 4)
        if not k:
            return {"mean": u, "var": d + A.square().sum(-1),
                    "nll": _nll(b, u, d, A.flatten(1, 2))}
        m, v, Y = self._dist(self.sensor(h[:, -k:]), 32)
        y, seen = readings(b)
        with torch.autocast(device_type=z.device.type, enabled=False):
            inv = seen/v.double()
            r = (y.double() - m.double()).flatten(1).unsqueeze(-1)
            f = Y.double().flatten(1, 2)
            eye = torch.eye(self.rank, device=z.device, dtype=f.dtype)
            wt = f.mT * inv.flatten(1).unsqueeze(1)
            prec = eye + wt @ f
            L = torch.linalg.cholesky(prec)
            rhs = wt @ r
            update = torch.cholesky_solve(rhs, L)
            a = A.double().flatten(1, 2)
            mean = (u + (a @ update).view_as(u)).to(u)
            # Banded latent dimension. Never materialize a Q-by-Q covariance.
            basis = torch.linalg.solve_triangular(L, a.mT, upper=False).mT
            var = (d + basis.square().sum(-1).view_as(u)).to(d)
            residual = (r - f @ update).squeeze(-1)
            nll = ((residual.square()*inv.flatten(1)).sum(1)
                   + update.square().sum((1, 2)) + (seen*v.double().log()).sum((1, 2))
                   + 2*L.diagonal(dim1=-2, dim2=-1).log().sum(1))
            result = {"mean": mean, "var": var, "nll": _nll(b, mean, d, basis),
                      "aux": .05*(nll/seen.sum((1, 2)).clamp_min(1)).mean()}
            if b.get("acquisition", True):
                # Expected query-risk reduction for revealing a whole time
                # series at a site; candidates with padded history contribute zero.
                w = b["w"].reshape(B, -1, 1)*b["cm"].unsqueeze(1)
                w = (w / w.sum((1, 2), keepdim=True).clamp_min(1e-8)).reshape(B, -1, 1)
                risk = basis.mT @ (basis * w)
                g = torch.linalg.solve_triangular(L, f.mT, upper=False).mT.view_as(Y)
                # Never differentiate sqrt(0) on padded history channels.
                g = g * (b["tm"][:, None] * v.double().rsqrt())[..., None]
                saved = torch.linalg.solve(eye + g.mT @ g, g.mT) @ g
                result["gain"] = (saved * risk[:, None]).sum((-1, -2)).clamp_min(0).to(u)
            return result
