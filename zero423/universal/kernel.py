"""A source-only kernel operator for aligned or scattered probe layouts.

Driver tokens have a fixed ordering, including histories sampled in time.
The aligned solver regresses all the probes jointly and chooses the extension
by spatial holdouts. The scattered solver fits a bounded-rank product kernel.
No query set statistics or target labels enter fitting or prediction.
"""
from itertools import combinations_with_replacement

import numpy as np
import torch
from torch import nn


def _summary(x):
    # Contiguous bins and trailing windows preserve several time scales.
    pieces = list(x.tensor_split(min(12, x.shape[1]), dim=1))
    pieces += [x[:, -n:] for n in (1, 4, 16, 48, 128) if n <= x.shape[1]]
    return torch.cat([p.mean(1) for p in pieces]+[x.std(1, unbiased=False)], 1)


def _coords(q):
    d = q - .5
    return torch.cat((d, d.norm(dim=-1, keepdim=True), d.square().sum(-1, keepdim=True)), -1)


def _spatial(q, k):
    # Shared dictionary. Radial alternatives are hypotheses tested at
    # withheld probes, with the centre fixed by normalized coordinates.
    u = _coords(q)
    if k == 'radial':
        return u[..., 2:3]
    if k == 'quadratic':
        return u[..., 3:]
    if k == 'plane':
        return u[..., :2]
    if k == 'axis0':
        return u[..., :1]
    if k == 'axis1':
        return u[..., 1:2]
    if k == 'constant':
        return u[..., :0]
    raise ValueError(k)


def _map(a, kind):
    # Return coefficients for each spatial basis, in probe space.
    n = len(a)
    eye = torch.eye(n, dtype=a.dtype, device=a.device)
    if kind in ('idw', 'idw1'):
        return eye
    if kind.startswith(('rbf', 'exp')):
        k = _radial(a, a, kind)
        # Regularized kernel with an unpenalized constant.
        h = torch.linalg.solve(k + 1.e-3 * eye, eye)
        offset = h.sum(0, keepdim=True) / h.sum()
        return torch.cat((offset, h - h.sum(1, keepdim=True)*offset), 0)
    x = _features(a, a, kind)
    # Weight the nearer rings when regressing a radial trend.
    w = (-(a-.5).square().sum(1)/.05).exp() if kind in (
        'radial', 'quadratic') else torch.ones_like(a[:, 0])
    m = x.T * w
    return torch.linalg.solve(m @ x + 1.e-7*eye.new_ones(len(m)).diag(), m)


def _radial(q, a, kind):
    d2 = (q.unsqueeze(-2)-a).square().sum(-1)
    if kind in ('idw', 'idw1'):
        w = (d2 + 1.e-14).reciprocal()
        if kind == 'idw1':
            w = w.sqrt()
        return w / w.sum(-1, keepdim=True)
    if kind.startswith('exp'):
        # Ordinary kriging with an exponential semivariogram.
        return (-d2.sqrt()/float(kind[3:])).exp()
    return (-.5*d2/float(kind[3:])**2).exp()


def _features(q, a, kind):
    one = torch.ones_like(q[..., :1])
    if kind in ('idw', 'idw1'):
        return _radial(q, a, kind)
    if kind.startswith(('rbf', 'exp')):
        return torch.cat((one, _radial(q, a, kind)), -1)
    return torch.cat((one, _spatial(q, kind)), -1)


def _extension(q, a, kind, coeff):
    """Blend a global trend into local residual interpolation at probes."""
    if kind in ('idw', 'idw1'):
        return _features(q, a, kind)
    trend = _features(q, a, kind) @ coeff
    residual = torch.eye(len(a), device=a.device, dtype=a.dtype)-_features(a, a, kind) @ coeff
    d2 = (q.unsqueeze(-2)-a).square().sum(-1)
    # Decay over about half of the median nearest-probe spacing.
    distances = (a[:, None]-a).square().sum(-1)
    radius2 = distances.topk(2, largest=False).values[:, 1].median().clamp_min(1.e-10)
    taper = (-2*d2.amin(-1, keepdim=True)/radius2).exp()
    return trend + taper * (_radial(q, a, 'idw') @ residual)


def _choices(a, y):
    # Simulate successively larger uninstrumented interiors plus spatial
    # block omissions.
    kinds = ('idw', 'idw1', 'constant', 'plane', 'axis0', 'axis1', 'radial',
             'quadratic', 'exp0.25', 'rbf0.12', 'rbf0.25', 'rbf0.5')
    n = len(a)
    if n < 6:
        return ['idw']*y.size(-1)
    errors = []
    order = (a-.5).square().sum(-1).argsort()
    folds = [order[:max(1, n//j)] for j in (12, 7, 5)]
    folds += [torch.cdist(a[order[i:i+1]], a)[0].argsort()[:max(1, n//12)]
              for i in range(min(6, n))]
    for omit in folds:
        keep = torch.ones(n, device=a.device, dtype=torch.bool)
        keep[omit] = False
        maps = torch.stack([_extension(a[omit], a[keep], k, _map(a[keep], k))
                            for k in kinds])
        pred = torch.einsum('kij,bjd->kbid', maps, y[:, keep])
        errors.append((pred-y[:, omit]).square().mean((1, 2)))
    # Against IDW, penalize heterogeneous gains across block shapes. This
    # is a stability criterion only, as the blocks overlap.
    errors = torch.stack(errors)
    gains = errors[:, :1]-errors
    robust = gains.mean(0) - gains.std(0)
    return [kinds[k] for k in robust.argmax(0).tolist()]


class Kernel(nn.Module):
    """Closed form empirical kernel. No optimizer or target context needed."""

    def _save(self, name, value):
        self.register_buffer(name, value.detach().contiguous())

    @torch.no_grad()
    def __init__(self, train, device, response=True, spatial='auto'):
        super().__init__()
        if train.name != 'train':
            raise ValueError('Kernel requires the source train view')
        if spatial not in ('auto', 'idw'):
            raise ValueError('spatial must be auto or idw')
        def data(value):
            return torch.tensor(np.asarray(value), device=device, dtype=torch.float64)

        n = train.n
        self.missing = None if response else dict(CH=-1, AR=8, AA=8, AG=8).get(train.task)
        x = torch.cat([self._summary(data(train.observations(slice(i, i+512))))
                       for i in range(0, n, 512)])
        self._save('mean', x.mean(0))
        xc = x-self.mean
        eig, vec = torch.linalg.eigh(xc.T @ xc/n)
        rank = min(24, max(1, int((eig > max(1.e-10, float(eig[-1])*1.e-7)).sum())))
        scale = eig[-rank:].clamp_min(1.e-6).sqrt()
        self._save('projection', (vec[:, -rank:]/scale).flip(1))
        tri = list(combinations_with_replacement(range(min(rank, 6)+1), 3))
        self._save('triples', torch.tensor(tri, device=device))
        z = self._driver(x)
        y = (data(train.y) - data(train.ym)) / data(train.ys)
        q = data(train.q)
        mask = None if train.mask is None else torch.tensor(train.mask, device=device, dtype=torch.bool)
        _, ids = np.unique(train.groups, return_inverse=True)
        hold = torch.tensor(ids % 5 == 0, device=device)
        if hold.all() or not hold.any():
            hold[:] = False
        self.aligned = q.ndim == 2 and len(q) <= 256 and mask is None
        if self.aligned:
            self._save('anchors', q)
            self.kernels = _choices(q, y) if spatial == 'auto' else ['idw']*y.size(-1)
            for i, kind in enumerate(self.kernels):
                self._save('map'+str(i), _map(q, kind))
            self._save('coef', self._fit(z, y.flatten(1), hold))
        else:
            if spatial == 'idw':
                raise ValueError('IDW requires shared source coordinates')
            if q.ndim == 2:
                q = q.expand(n, -1, -1)
            valid = q if mask is None else q[mask]
            valid = valid.reshape(-1, 2)
            lo, hi = valid.amin(0), valid.amax(0)
            self._save('lo', lo)
            self._save('span', (hi-lo).clamp_min(1.e-4))
            # Tensor features stay below 1,000 even on a 256-probe source.
            line = int(((hi-lo) > 1.e-5).sum()) < 2
            grids = [torch.linspace(0., 1., 7 if line else 4, device=device, dtype=q.dtype)
                     if v else q.new_zeros(1) for v in ((hi-lo) > 1.e-5).tolist()]
            self._save('knots', torch.cartesian_prod(*grids))
            self.band = .21 if line else .29
            self.width = min(960//(len(self.knots)+3), z.shape[1])
            features = self._basis(q)
            dims = self.width*features.size(-1)
            # Stream the normal equations to avoid retaining all product rows.
            stats = z.new_zeros(2, dims, dims+y.size(-1))
            rows = min(512, max(1, 8192//q.size(1)))
            for start in range(0, n, rows):
                sl = slice(start, start+rows)
                phi = (z[sl, None, :self.width, None]*features[sl, :, None, :]).flatten(2)
                for k in (0, 1):
                    use = (hold[sl] == bool(k))[:, None].expand_as(phi[:, :, 0])
                    if mask is not None:
                        use = use & mask[sl]
                    a = phi[use]
                    if len(a):
                        stats[k].addmm_(a.T, torch.cat((a, y[sl][use]), 1))
            self._save('coef', self._solve(stats, bool(hold.any())).view(
                self.width, features.size(-1), y.size(-1)))

    def _summary(self, x):
        if self.missing is not None:
            x = x.clone()
            x[..., self.missing] = 0.
        return _summary(x)

    def _driver(self, x):
        z = ((x-self.mean) @ self.projection).clamp(-5., 5.)
        h = torch.cat((torch.ones_like(z[:, :1]), z), 1)
        terms = h[:, self.triples].prod(-1)
        # Reorder by degree for any subsequent rank truncation.
        return torch.cat((h, .27*terms[:, self.triples[:, 1] > 0]), 1)

    def _basis(self, q):
        t = ((q-self.lo)/self.span).clamp(-.1, 1.1)
        k = (-.5*(t.unsqueeze(-2)-self.knots).square().sum(-1)/self.band**2).exp()
        return torch.cat((torch.ones_like(t[..., :1]), t-.5, k), -1)

    def _fit(self, z, y, hold):
        joint = torch.cat((z, y), 1)
        stats = torch.stack([z[k].T @ joint[k] for k in (~hold, hold)])
        return self._solve(stats, bool(hold.any()))

    def _solve(self, stats, tune):
        d = stats.size(1)
        def solve(part, lam):
            a, b = part[:, :d], part[:, d:]
            ident = torch.eye(d, device=a.device, dtype=a.dtype)
            return torch.linalg.solve(a + lam*a[0, 0].clamp_min(1.)*ident, b)
        self.ridge = .001
        if tune:
            def loss(lam):
                b = solve(stats[0], lam)
                return ((stats[1, :, :d]@b - 2*stats[1, :, d:])*b).sum().item()
            self.ridge = min((1.e-6, 1.e-4, .001, .01, .1, 1.), key=loss)
        return solve(stats.sum(0), self.ridge)

    def forward(self, x, q, ctx=None):
        z = self._driver(self._summary(x.double()))
        q = q.double()
        if self.aligned:
            p = (z @ self.coef).view(len(x), len(self.anchors), -1)
            vals = []
            for i, kind in enumerate(self.kernels):
                w = _extension(q, self.anchors, kind, getattr(self, 'map'+str(i)))
                vals.append((w*p[:, None, :, i]).sum(-1))
            out = torch.stack(vals, -1)
        else:
            coeff = torch.einsum('bi,ijd->bjd', z[:, :self.width], self.coef)
            out = self._basis(q) @ coeff
        return out.float()
