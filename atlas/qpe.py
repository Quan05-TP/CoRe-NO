"""Query-preserving elimination on a Gaussian latent separator tree.

For each of K global mixture components a child separator, conditional on
its parent s, is h = A s + e, e ~ N(0,I-AA'). All separator marginals
are whitened. Restricting A to rank r removes transmission directions,
but integrates the dropped variance back into the conditional noise.

The implementation uses padded fixed-shape dense blocks. Rank is the
dimension of the transmitted signal, not a claim of sparse FLOP savings.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F


def _t(x):
    return x.transpose(-1, -2)


def _eye(x):
    return torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)


def _sym(a):
    return (a + _t(a)) * .5


class Message(NamedTuple):
    j: torch.Tensor  # [..., nodes, d, d]
    b: torch.Tensor  # [..., nodes, d, 1]
    a: torch.Tensor  # [..., nodes, 1, 1]


class Conditional(NamedTuple):
    linear: torch.Tensor
    offset: torch.Tensor
    cov: torch.Tensor


def _chol(x):
    # Cholesky without device-host synchronization on every tree level.
    # The likelihood and training loop must reject non-finite results.
    l, info = torch.linalg.cholesky_ex(_sym(x))
    return l.masked_fill(info[..., None, None].ne(0), float('nan'))


def eliminate(child: Message, transition: torch.Tensor):
    """Integrate h out of p(h | s) times a local canonical likelihood.

    b and a use trailing singleton axes. Cholesky on I+L'JL avoids
    explicitly forming (I-AA')^-1 and cancellation of large precisions.
    The saved conditional is h | s, observations within this subtree.
    """
    j, b, a = child
    eye = _eye(j)
    l = _chol(eye - transition @ _t(transition))
    chol = _chol(eye + _t(l) @ j @ l)
    h = l @ torch.cholesky_solve(_t(l), chol)
    h = _sym(h)
    # B = I + L' J L.  Work in the whitened basis to avoid subtracting
    # nearly equal matrices in A - H J A under precise observations.
    w = torch.linalg.solve_triangular(l, transition, upper=False)
    u = torch.cholesky_solve(w, chol)
    gain = l @ u
    t = torch.linalg.solve_triangular(chol, _t(l) @ b, upper=False)
    offset = l @ torch.linalg.solve_triangular(_t(chol), t, upper=True)
    logdet_half = chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)[..., None, None]
    msg = Message(_sym(_t(w) @ (w - u)), _t(gain) @ b,
                  a + .5 * _t(t) @ t - logdet_half)
    return msg, Conditional(gain, offset, h)


def tree_posterior(leaf: Message, transitions):
    """Exact posterior moments, log marginal evidence, and backsolve tree.

    Transitions run from finest to coarsest, each level ordered by siblings.
    Query/sensor residuals shared at an eliminated node are represented by
    the same conditional covariance. No independent-residual approximation
    is made between different readouts of a separator.
    """
    msg = leaf
    saved = []
    for i, transition in enumerate(transitions):
        up, cond = eliminate(msg, transition)
        saved.append(cond)
        parents = transitions[i+1].size(-3) if i+1 < len(transitions) else 1
        msg = Message(*(v.unflatten(-3, (parents, -1)).sum(-3) for v in up))
    if msg.j.shape[-3] != 1:
        raise ValueError("tree must terminate in one root")
    chol = _chol(_eye(msg.j) + msg.j)
    cov = torch.cholesky_solve(_eye(msg.j).expand_as(msg.j), chol)
    t = torch.linalg.solve_triangular(chol, msg.b, upper=False)
    mean = torch.linalg.solve_triangular(_t(chol), t, upper=True)
    logz = (msg.a + .5 * _t(t) @ t).squeeze(-1).squeeze(-1)
    logz = logz - chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    moments = [(mean, cov)]
    for gain, offset, noise in reversed(saved):
        children = gain.size(-3) // mean.size(-3)
        mean = gain @ mean.repeat_interleave(children, -3) + offset
        cov = noise + gain @ cov.repeat_interleave(children, -3) @ _t(gain)
        moments.append((mean, cov))
    return moments[::-1], logz.squeeze(-1), saved


def leaf_cross_covariance(moments, saved):
    """Dense leaf/leaf posterior blocks, needed only at acquisition time."""
    cov = moments[-1][1].unsqueeze(-3)
    for i in reversed(range(len(saved))):
        gain, _, noise = saved[i]
        children = gain.size(-3) // cov.size(-3)
        cov = cov.repeat_interleave(children, -4).repeat_interleave(children, -3)
        cov = gain.unsqueeze(-3) @ cov @ _t(gain).unsqueeze(-4)
        same = torch.eye(gain.shape[-3], dtype=gain.dtype, device=gain.device)
        cov = cov + same[..., None, None] * noise.unsqueeze(-3)
    return cov


class Readout(NamedTuple):
    index: torch.Tensor       # B,P
    linear: torch.Tensor      # B,K,P,C,D
    offset: torch.Tensor      # B,K,P,C
    noise: torch.Tensor       # B,K,P,C


def _at(v, index):
    # v: B,K,leaf,...  index: B,P  -> B,K,P,...
    index = index[:, None].reshape(index.size(0), 1, -1, *([1]*(v.ndim-3)))
    return v.gather(2, index.expand(-1, v.size(1), -1, *v.shape[3:]))


def likelihood(obs, values, valid, leaves):
    """Canonical likelihood of each *revealed* vector-valued reading."""
    index, d, offset, var = obs
    valid = valid[:, None]
    precision = valid.to(var.dtype) / var
    diff = torch.where(valid, values[:, None] - offset, 0.)
    rhs = precision * diff
    j = _t(d) @ (d * precision.unsqueeze(-1))
    b = _t(d) @ rhs.unsqueeze(-1)
    a = -.5 * (diff * rhs + valid * (math.log(2*math.pi)+var.log())).sum(-1)
    def accumulate(v):
        target = v.new_zeros(*v.shape[:2], leaves, *v.shape[3:])
        return target.scatter_add(2, index[:, None, :, None, None].expand_as(v), v)
    return Message(accumulate(j), accumulate(b), accumulate(a[..., None, None]))


def _project(readout, posterior):
    index, d, offset, var = readout
    mu, cov = posterior
    mean = offset + (d @ _at(mu, index)).squeeze(-1)
    variance = var + ((d @ _at(cov, index))*d).sum(-1)
    return mean, variance


def _prior_shift(force, transitions):
    """Compute C_prior @ force in two tree traversals, in linear space.

    Known driving conditions induce a linear tilt of each leaf's prior.
    Thus sender and receiver use the very same compressed transmission
    path even on tasks without any optional observations.
    """
    saved = []
    for i, a in enumerate(transitions):
        parents = transitions[i+1].size(-3) if i+1 < len(transitions) else 1
        to_parent = _t(a) @ force
        saved.append((a, force - a @ to_parent))
        force = to_parent.unflatten(-3, (parents, -1)).sum(-3)
    for a, shift in reversed(saved):
        force = a @ force.repeat_interleave(a.size(-3)//force.size(-3), -3) + shift
    return force


def _shift_readout(readout, mu):
    index, d, offset, var = readout
    return Readout(index, d, offset + (d @ _at(mu, index)).squeeze(-1), var)


def _cayley(m):
    """Orthonormal basis, including at repeated/zero singular values."""
    skew = (m - _t(m)) / math.sqrt(2*m.shape[-1])
    eye = _eye(m)
    q, info = torch.linalg.solve_ex(eye + skew, eye - skew)
    return q.masked_fill(info[..., None, None].ne(0), float('nan'))


def _location(x):
    freq = x.new_tensor([1., 2., 4., 8.]) * math.pi
    t = (x.unsqueeze(-1) * freq).flatten(-2)
    return torch.cat((x, t.sin(), t.cos()), dim=-1)


def _centres(level):
    center, size = torch.full((1, 2), .5), torch.ones(1, 2)
    for i in range(level):
        size[0, i%2] *= .5
        offset = torch.zeros_like(size)
        offset[0, i%2] = size[0, i%2] * .5
        center = torch.stack((center-offset, center+offset), 1).flatten(0, 1)
    return center, size


def _membership(x, level):
    # Exact dyadic partition e.g. level=3 gives x-high,y-high,x-low.
    address = torch.zeros(x.shape[:2], dtype=torch.long, device=x.device)
    unit = x.clamp(0, 1 - torch.finfo(x.dtype).eps)
    for i in range(level):
        high = (unit[..., i%2] * (2**(i//2+1))).long() & 1
        address = address*2 + high
    return address


class QPE(nn.Module):
    """Joint probabilistic operator with a shared public-information trunk.

    Input coordinates are normalized to [0,1]. The separator hierarchy is
    independent of query positions and of every revealed sensor value.
    Optional sensor positions enter the prior, NEVER readings or mask.
    """
    def __init__(self, variant='QPE', width=128, depth=3):
        super().__init__()
        if variant not in {'QPE', 'NoClosure', 'BoundaryOnly', 'EnergyRank',
                           'NoCompression', 'OneComponent', 'FlatTree', 'NoGain'}:
            raise ValueError(variant)
        if depth < 1:
            raise ValueError("need at least two leaves")
        self.variant, self.depth = variant, depth
        self.k = k = 1 if variant == 'OneComponent' else 4
        self.d = d = 20
        def mlp(f, out):
            return nn.Sequential(nn.Linear(f, width), nn.SiLU(), nn.Linear(width, out))
        self.tokens = mlp(8+18, width)
        self.candidates = mlp(18, width)
        self.context = mlp(32+4+32, width)
        self.spatial = mlp(18+2, width)
        self.refine = nn.ModuleList(nn.Sequential(nn.LayerNorm(width),
                                                   mlp(width, width)) for _ in range(2))
        self.mode = nn.Linear(width, k)
        self.force = nn.Linear(width, k*d)
        self.edge = nn.Sequential(nn.LayerNorm(2*width), mlp(2*width, 3*d*d+d+1))
        self.location = mlp(18+2, width)
        self.decoder = nn.Sequential(nn.LayerNorm(width), mlp(width, width), nn.SiLU())
        self.queries = nn.Linear(width, k*4*(d+2))
        self.sensors = nn.Linear(width, k*32*(d+2))
        self.calibration = mlp(4, 1)
        for level in range(depth+1):
            center, size = _centres(level)
            self.register_buffer('centers'+str(level), center, persistent=False)
            self.register_buffer('size'+str(level), size, persistent=False)
        # Deterministic common random numbers for all candidate comparisons.
        samples = torch.quasirandom.SobolEngine(33, scramble=True, seed=920).draw(16)
        self.register_buffer('uniform', samples[:, 0])
        self.register_buffer('normal', torch.special.ndtri(samples[:, 1:].clamp(1e-6,1-1e-6)))
        self._counter = 0

    def _geometry(self, level, swap=False):
        center, size = getattr(self, 'centers'+str(level)), getattr(self, 'size'+str(level))
        if swap:
            return center.flip(-1),size.flip(-1)
        return center,size

    def _encode(self, batch, levels):
        x, sx, valid = batch['x'], batch['sx'], batch['xm'].bool()
        x = x.masked_fill(~valid[..., None], 0.)
        tok = self.tokens(torch.cat((x[..., :2],torch.asinh(x[..., 2:]),_location(x[..., :2])), -1))
        cand = self.candidates(_location(sx))
        meta = self.context(torch.cat((batch['ctx'], batch['cm'], batch['tm']), -1).to(x))
        results = []
        for level in levels:
            centers, size = self._geometry(level,batch.get('swap_partition',False))
            def pool(values, coords, enabled=None):
                delta = (coords[:, None] - centers[:, None]) / size[:, None]
                kernel = (1 - delta.abs()).clamp_min(0.).prod(-1)
                if enabled is not None:
                    kernel = kernel * enabled[:, None]
                return (kernel @ values) / kernel.sum(-1, keepdim=True).clamp_min(1.)
            h = pool(tok, x[..., :2], valid) + pool(cand, sx)
            spatial = self.spatial(torch.cat((_location(centers), size.expand_as(centers)), -1))
            h = h + spatial + meta[:, None]
            for block in self.refine:
                h = h + block(h)
            results.append(h)
        return results

    def _transition(self, child, parent, fixed_rank=None):
        d = self.d
        paired = torch.cat((child, parent.repeat_interleave(child.size(1)//parent.size(1), 1)), -1)
        feature = self.edge(paired)
        m = feature[..., :3*d*d].unflatten(-1, (3, d, d))
        left, right, p = _cayley(m).unbind(-3)
        g = .965 * torch.sigmoid(1.1 + feature[..., -d-1:-1])
        raw = (left * g.unsqueeze(-2)) @ _t(right)
        compressed = raw
        if self.variant == 'EnergyRank':
            keep = (g.argsort(-1, descending=True).argsort(-1) < 12).to(g)
            compressed = (left * (g*keep).unsqueeze(-2)) @ _t(right)
        elif self.variant != 'NoCompression':
            # Four obligatory columns, four optional groups of four more.
            # A monotone score offset makes the budget allocation nested.
            score = feature[..., -1:] - .35 * torch.arange(4, device=feature.device)
            flat = score.flatten(1)
            k = flat.size(1)//2
            best = flat.topk(k, 1)
            mask = torch.zeros_like(flat).scatter(1, best.indices, 1.)
            if self.training:
                soft = torch.sigmoid((flat-best.values[:, -1:].detach())/.25)
                mask = mask + (soft-soft.detach())
            if fixed_rank is not None:
                if fixed_rank not in (4,8,12,16,20):
                    raise ValueError('rank must be 4, 8, 12, 16 or 20')
                keep = (torch.arange(d,device=g.device)<fixed_rank).to(g)
            else:
                groups = F.pad(mask.unflatten(1, (-1,4)), (1,0), value=1.)
                keep = groups.repeat_interleave(4, -1)
            compressed = (p * keep.unsqueeze(-2)) @ (_t(p) @ raw)
        # Mixture components share the separator transport, not their
        # canonical drives or readout factors.
        return compressed[:, None], raw[:, None]

    def _read(self, pos, h, level, sensor=False, swap=False):
        index = _membership(pos.flip(-1) if swap else pos, level)
        centers, size = self._geometry(level,swap)
        delta = (pos - centers[index]) / size
        local = h.gather(1, index[..., None].expand(-1,-1,h.size(-1)))
        feat = self.decoder(local + self.location(torch.cat((_location(pos), delta), -1)))
        head, c = (self.sensors,32) if sensor else (self.queries,4)
        value = head(feat).unflatten(-1, (self.k, c, self.d+2)).transpose(1, 2)
        noise = F.softplus(value[..., -1] - 1.5) + .001
        return Readout(index, value[..., :self.d] / math.sqrt(self.d), value[..., -2], noise)

    @torch.no_grad()
    def _future_sketch(self, batch, level, fine, parent_count, raw):
        """Future sensor influence from siblings, whitened one site at a time.

        Across-site correlations are approximated by a randomized sketch;
        the posterior and its likelihood still include their full dependence.
        Only locations and availability enter here, never withheld values.
        """
        b, n = fine.shape[:2]
        ix, dy, _, noise = self._read(batch['sx'],fine,level,sensor=True,
                                       swap=batch.get('swap_partition',False))
        valid = batch['tm'][:,None,None,:,None] & ~batch['mask'][:,None,:,None,None]
        dy = dy.double() * valid
        chol = _chol(dy @ _t(dy) + torch.diag_embed(noise.double()))
        whitened = torch.linalg.solve_triangular(chol,dy,upper=False)
        sketch = torch.randn(b,1,ix.size(1),32,4,device=dy.device,dtype=fine.dtype).double()
        signal = _t(whitened) @ sketch
        pooled = dy.new_zeros(b,self.k,n,self.d,4)
        pooled.scatter_add_(2,ix[:,None,:,None,None].expand_as(signal),signal)
        on_parent = _t(raw.double()) @ pooled
        region = on_parent.unflatten(2,(parent_count,-1)).sum(3)
        siblings = region.repeat_interleave(n//parent_count,2)-on_parent
        return (siblings/siblings.norm(dim=-2,keepdim=True).clamp_min(1e-6)).to(fine.dtype)

    def _auxiliary(self, batch, level, parent, fine, coarse, transition, raw):
        """Closure on the same physical query panel and virtual evidence.

        A tilt exp(v' s) of the standardized parent induces mean v and
        preserves its covariance. The change of a child's conditional
        readout is D A v; D A is the exact cross-gain for these probes.
        Four panel points lie on the outer boundary of the parent and the
        remainder are sampled within each child.
        """
        b, n = fine.shape[:2]
        swap = batch.get('swap_partition',False)
        centers, size = self._geometry(level,swap)
        probe = torch.rand(n, 16, 2, device=fine.device, dtype=fine.dtype) - .5
        axis = (level-1+int(swap)) % 2
        probe[:, :4, axis] = torch.arange(n, device=fine.device).remainder(2)[:, None]*.998-.499
        pos = (centers[:, None]+probe*size).flatten(0,1)[None].expand(b,-1,-1)
        def panel(h, scale):
            _, d, offset, noise = self._read(pos, h, scale,swap=swap)
            return tuple(v.unflatten(2, (n,16)) for v in (d,offset,noise))
        d, offset, var = panel(fine, level)
        valid = batch['cm'][:,None,None,None,:].to(d)
        v = torch.randn(b,1,n,self.d,8, device=d.device, dtype=d.dtype)
        v[..., 0] = 0.
        v[..., 1] = 0.
        v[..., 0, 1] = 1.
        if batch['sx'].size(1):
            directed = self._future_sketch(batch,level,fine,coarse.size(1),raw)
            v = v.expand(-1,self.k,-1,-1,-1).clone()
            v[..., 4:] = torch.where(directed.square().sum(-2,keepdim=True)>1e-4,
                                    directed, v[...,4:])
        # The teacher and the probes cannot change to game the loss.
        pre = d.detach().flatten(3,4)
        delta = pre @ ((raw.detach()-transition) @ v)
        distortion = (delta.unflatten(3,(16,4)).square()*valid[...,None]).mean()
        aux = .05*distortion if self.variant not in {'EnergyRank','NoCompression'} else d.new_zeros(())
        if self.variant == 'NoClosure':
            return aux
        dc, oc, vc = panel(coarse, parent)
        transmitted = d.flatten(3,4) @ transition
        gain_err = (transmitted-dc.flatten(3,4)).unflatten(3,(16,4))
        response = (gain_err.flatten(3,4) @ v).unflatten(3,(16,4))
        mean_err = (response + (offset-oc).unsqueeze(-1)).square().mean(-1)
        var_err = (var + d.square().sum(-1) - vc - dc.square().sum(-1)).square()
        error = (mean_err + var_err + gain_err.square().sum(-1))*valid
        if self.variant == 'BoundaryOnly':
            error = error[..., :4, :]
        return aux + .1*error.mean()

    def _gain(self, batch, readout, sensors, moments, saved, weights):
        """Expected reduction in posterior squared error, under our model.

        Sample each candidate's *entire* vector history jointly, reweight
        all mixture components, and use exact within-component conditioning.
        Candidate values in the input never enter these simulations.
        """
        with torch.no_grad():
            # Fixed quantiles bound acquisition memory for dense queries.
            ix, d, offset, _ = readout
            wp = batch['w'].clamp_min(0).to(d)
            if ix.shape[1] > 16:
                cdf = wp.cumsum(-1)
                u = (torch.arange(16, device=wp.device, dtype=wp.dtype)+.5)/16
                selected = torch.searchsorted(cdf, cdf[:, -1:] * u).clamp_max(ix.size(1)-1)
                def take(t):
                    return t.gather(2, selected[:,None,:,None].expand(-1,self.k,-1,t.size(-1)))
                ix = ix.gather(1, selected)
                d = take(d.flatten(-2)).unflatten(-1,(4,self.d))
                offset = take(offset)
                wp = wp.new_ones(wp.size(0),16)
            valid = batch['tm'][:,None,None].bool()
            iy, dy, oy, vy = sensors
            dy = dy * valid.unsqueeze(-1)
            vy = torch.where(valid, vy, 1.)
            mean, cov = moments[0]
            ymu = (oy + (dy @ _at(mean, iy)).squeeze(-1))*valid
            ycov = dy @ _at(cov, iy) @ _t(dy) + torch.diag_embed(vy)
            chol = _chol(ycov)
            full = leaf_cross_covariance(moments, saved)
            pair = ix.unsqueeze(-1)*full.size(3)+iy.unsqueeze(1)
            cross = _at(full.flatten(2,3), pair.flatten(1)).unflatten(2,pair.shape[1:])
            # U=(query,channel), stage dimensions B,K,candidate,U,time.
            xy = d.unsqueeze(3) @ cross @ _t(dy).unsqueeze(2)
            xy = xy.transpose(2,3).flatten(3,4)
            w = (wp[...,None]*batch['cm'][:,None]).flatten(1)
            w = w / w.sum(-1,keepdim=True).clamp_min(1e-8)
            prior = offset + (d @ _at(mean,ix)).squeeze(-1)
            prior = prior.flatten(-2)
            mix_mean = (prior*weights[...,None]).sum(1)
            # Inverse CDF stratification, common across candidate sites.
            which = (weights.cumsum(1).unsqueeze(-1) < self.uniform).sum(1).clamp_max(self.k-1)
            draw = ymu[...,None] + chol @ self.normal.to(chol).t()
            draws = draw.gather(1, which[:,None,None,None,:].expand_as(draw[:, :1]))
            residual = draws - ymu[...,None]
            z = torch.linalg.solve_triangular(chol, residual, upper=False)
            rel_logp = -.5*z.square().sum(-2) - chol.diagonal(dim1=-2,dim2=-1).log().sum(-1,keepdim=True)
            wk = (rel_logp + weights.clamp_min(1e-35).log()[...,None,None]).softmax(1)
            changed = xy @ torch.linalg.solve_triangular(_t(chol), z, upper=True)
            post = ((prior[:,:,None,:,None]+changed)*wk.unsqueeze(-2)).sum(1)
            base = ((post-mix_mean[:,None,:,None]).square().mean(-1)*w[:,None]).sum(-1)
            sig = (ycov.diagonal(dim1=-2,dim2=-1)*valid).mean((1,3))
            entropy = -(weights*weights.clamp_min(1e-35).log()).sum(-1, keepdim=True)
            feat = torch.stack((base.log1p(), sig, entropy.expand_as(base),
                                batch['mask'].to(base).mean(-1,keepdim=True).expand_as(base)), -1)
        if self.variant == 'NoGain':
            return base
        return base * (2*self.calibration(feat.to(self.calibration[0].weight)).squeeze(-1).sigmoid())

    def forward(self, batch):
        # Do not autocast the analytic likelihood, compression or solves.
        with torch.autocast(batch['x'].device.type, enabled=False):
            return self._forward(batch)

    def _forward(self, batch):
        levels = [self.depth, 0] if self.variant == 'FlatTree' else list(range(self.depth,-1,-1))
        features = self._encode(batch, levels)
        leaves = features[0].size(1)
        prior_logits = self.mode(features[-1][:,0]).log_softmax(-1)
        force = self.force(features[0]).unflatten(-1,(self.k,self.d)).transpose(1,2).unsqueeze(-1)
        transitions = []
        aux = force.new_zeros(())
        if self.training:
            self._counter += 1
        for i, (h, parent) in enumerate(zip(features,features[1:])):
            a, raw = self._transition(h, parent,batch.get('fixed_rank'))
            transitions.append(a)
            if self.training and self._counter%(4*(len(levels)-1)) == i*4:
                aux = 4*self._auxiliary(batch, levels[i],levels[i+1],h,parent,a,raw)
        # The small precision blocks can be ill-conditioned when a high
        # confidence reading is repeated at many sites. Keep factorization,
        # log evidence subtraction and posterior covariances in FP64 together.
        # Neural features and learned heads retain the original parameter dtype.
        transitions = [a.double() for a in transitions]
        shift = _prior_shift(force.double(), transitions)
        def read(pos, sensor=False):
            index, d, off, noise = self._read(pos, features[0], levels[0], sensor,
                                              batch.get('swap_partition',False))
            return _shift_readout(Readout(index,d.double(),off.double(),noise.double()),shift)
        query = read(batch['q'])
        if batch['sx'].size(1):
            sensors = read(batch['sx'], sensor=True)
            observed = batch['mask'].bool().unsqueeze(-1) & batch['tm'].bool().unsqueeze(1)
            evidence = likelihood(sensors, batch['sy'], observed, leaves)
        else:
            sensors = None
            zeros = torch.zeros_like(shift)
            evidence = Message(zeros.expand(-1,-1,-1,-1,self.d), zeros, zeros[..., :1,:])
        moments, logz, saved = tree_posterior(evidence, transitions)
        log_prior_evidence = prior_logits + logz
        weights = log_prior_evidence.softmax(-1)
        comp, comp_var = _project(query,moments[0])
        p = weights[...,None,None]
        mean = (comp*p).sum(1)
        var = ((comp_var+(comp-mean[:,None]).square())*p).sum(1)

        def nll(y):
            # log p(U | Y) = log p(U,Y) - log p(Y), including correlations.
            with torch.autocast(force.device.type, enabled=False):
                valid = batch['cm'][:,None].bool() & batch['w'][...,None].gt(0)
                target = likelihood(query, y, valid, leaves)
                joint = Message(*(v+w for v,w in zip(evidence,target)))
                _, joint_z, _ = tree_posterior(joint,transitions)
                logp = ((prior_logits+joint_z).logsumexp(-1)
                        - log_prior_evidence.logsumexp(-1))
                return -(logp/valid.sum((1,2)).clamp_min(1)).mean()

        out = dict(mean=mean.to(force), var=var.to(force), nll=nll, aux=aux)
        if sensors is not None and batch.get('acquisition', True):
            out['gain'] = self._gain(batch,query,sensors,moments,saved,weights).to(force)
        return out
