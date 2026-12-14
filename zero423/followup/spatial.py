"""Fixed sparse source probes, target drive only. No target field observations.

Fit a low dimensional response at permitted training coordinates, then extend
the mean and the fluctuations separately. The spatial validation folds remove
whole neighbourhoods of *training* probes. They never touch the evaluation set.
"""
from itertools import combinations_with_replacement

import numpy as np
import torch
from torch import nn


# length scales are in the normalized physical coordinate system
KERNELS = ('idw', 'linear', 'tps', 'cubic', 'm0.12', 'm0.25', 'm0.5',
           'm1.0', 'g0.1', 'g0.2', 'g0.35', 'g0.55')


def _sq(a, b):
    return ((a[..., :, None, :] - b) ** 2).sum(-1)


def _idw(d2):
    inv = 1. / (d2 + 1.e-14)
    return inv / inv.sum(-1, keepdims=True)


def _kernel(d2, kind, lib):
    r = lib.sqrt(d2 + 1.e-18)
    if kind == 'linear':
        return -r
    if kind == 'cubic':
        return r*d2
    if kind == 'tps':
        return d2*lib.log(r)
    length = float(kind[1:])
    if kind[0] == 'm':
        u = r * (3. ** .5 / length)
        return (1. + u) * lib.exp(-u)
    return lib.exp(-(.5 / length**2)*d2)


def _solve(a, kind):
    """RBF weights with affine reproduction and interpolatory stabilization.

    Narrow probe spacings can make Gaussian solves ill-conditioned. Add a
    nugget to the radial block and extend its residual at observed coordinates
    with a cardinal inverse-distance interpolant. Thus querying the probes
    recovers the predicted probe values in both model variants.
    """
    n = len(a)
    if kind == 'idw':
        return np.zeros((n+3, n)), np.eye(n)
    gram = _kernel(_sq(a, a), kind, np)
    poly = np.column_stack((np.ones(n), a))
    jitter = 2.e-3 if kind.startswith('g') else 1.e-7
    matrix = np.block([[gram + jitter*np.eye(n), poly],
                       [poly.T, np.zeros((3, 3))]])
    rhs = np.eye(n+3, n)
    weights = np.linalg.solve(matrix, rhs)
    return weights, jitter * weights[:n]


def _choose(a, values):
    """Choose per channel on held spatial blocks, separating bias and variance."""
    n = len(a)
    centroid = (a.min(0) + a.max(0)) / 2.
    # Probe points on the inner edge of the observed annulus are closer to
    # the extrapolation regime than corners at the outer boundary.
    order = np.lexsort((a[:, 1], a[:, 0], ((a-centroid)**2).sum(1)))
    score = np.zeros((2, values.shape[-1], len(KERNELS)))
    # Sufficient statistics of the probe fields. The common scaling of any
    # one channel cancels in the comparison of kernels for that channel.
    mean = values.mean(0)
    centered = values-mean
    covariance = np.einsum('nic,njc->cij', centered, centered) / len(values)
    d2 = _sq(a, a)
    folds = 0
    for j in order[:min(12, n)]:
        for radius in (.18, .26):
            ids = np.flatnonzero(d2[j] > radius**2)
            if len(ids) < 4 or np.linalg.matrix_rank(a[ids]-a[ids].mean(0)) < 2:
                continue
            w = np.zeros((len(KERNELS), n))
            w[:, j] = -1.
            d = d2[j, ids]
            interp = _idw(d)
            for i, kind in enumerate(KERNELS):
                if kind == 'idw':
                    w[i, ids] = interp
                else:
                    basis, correction = _solve(a[ids], kind)
                    feature = np.r_[_kernel(d, kind, np), 1., a[j]]
                    w[i, ids] = feature @ basis + interp @ correction
            score[0] += (mean.T @ w.T)**2
            score[1] += np.einsum('ki,cij,kj->ck', w, covariance, w)
            folds += 1
    if not folds:
        raise ValueError("not enough training anchors for neighbourhood validation")
    return score / folds


def _modes(a, energy, cap):
    # FP64 small Gram matrix. Fix signs so repeated construction agrees.
    eig, u = np.linalg.eigh(a.T @ a / len(a))
    eig, u = eig[::-1].clip(min=0), u[:, ::-1]
    k = min(cap, len(eig), 1 + np.searchsorted(eig.cumsum(), eig.sum()*energy))
    u = u[:, :k].copy()
    u *= np.sign(u[np.abs(u).argmax(0), np.arange(k)])
    return u, np.sqrt(eig[:k])


class Spatial(nn.Module):
    """Train-only POD with a cubic ridge trend and a learned residual.

    The simple ablation has the identical branch and anchor losses. It uses
    inverse squared distance for every output instead of spatial validation.
    """
    def __init__(self, train, width=64, simple=False):
        super().__init__()
        if train.name != 'train' or train.task not in ('LDC', 'HX'):
            raise ValueError("Spatial requires the LDC or HX train view")
        a = np.asarray(train.q, dtype=np.float64)
        y = (np.asarray(train.y, dtype=np.float64) - train.ym) / train.ys
        if (a.ndim != 2 or a.shape != (y.shape[1], 2) or train.mask is not None
                or len(np.unique(a, axis=0)) != len(a)):
            raise ValueError("fixed, unique, unpadded training anchors required")
        self.dout = y.shape[2]
        self.simple = bool(simple)

        def buffer(name, value):
            self.register_buffer(name, torch.tensor(np.ascontiguousarray(value), dtype=torch.float32))

        buffer('anchors', a)
        # The x token order is fixed across this pair of benchmarks.
        x = train.observations(slice(None))[:, :, 2:].astype('f8').reshape(len(y), -1)
        xm = x.mean(0)
        load, scale = _modes(x-xm, 1.-1.e-9, 8)
        proj = load / np.maximum(scale, 1.e-6)
        z = np.clip((x-xm) @ proj, -6., 6.)
        buffer('xm', xm)
        buffer('proj', proj)
        # Index zero is the constant feature. Cubics with this extra feature
        # include every monomial of degree <= 3 exactly once.
        tri = np.array(list(combinations_with_replacement(range(z.shape[1]+1), 3)))
        self.register_buffer('tri', torch.tensor(tri.T.copy(), dtype=torch.long))
        phi = np.column_stack((np.ones(len(z)), z))[:, tri].prod(-1)
        mean = y.mean(0)
        centered = (y-mean).reshape(len(y), -1)
        modes, _ = _modes(centered, 1.-1.e-5, 16)
        coef = centered @ modes
        ridge = np.linalg.solve(phi.T @ phi + len(y)*1.e-6*np.eye(phi.shape[1]), phi.T @ coef)
        residual = coef-phi @ ridge
        buffer('trend', ridge)
        buffer('scale', np.maximum(residual.std(0), 1.e-6))
        buffer('mean', mean)
        buffer('modes', modes.T.reshape(-1, *mean.shape))
        self.branch = nn.Sequential(nn.Linear(z.shape[1], width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU(),
                                    nn.Linear(width, modes.shape[1]))
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)
        self.driver_rank = z.shape[1]
        self.field_rank = modes.shape[1]
        self.cv_mse = None if simple else _choose(a, y)
        choice = np.zeros((2, self.dout), int) if simple else self.cv_mse.argmin(2)
        self.kernels = [[KERNELS[j] for j in row] for row in choice]
        # Pre-extend each mode separately. No geometry solve in forward.
        self.specs = []
        bank = np.vstack((mean[None], modes.T.reshape(-1, *mean.shape)))
        extra = np.zeros_like(bank)
        for part, region in enumerate((slice(0, 1), slice(1, None))):
            for ch, kind in enumerate(self.kernels[part]):
                if kind == 'idw':
                    extra[region, :, ch] = bank[region, :, ch]
                    continue
                basis, correction = _solve(a, kind)
                values = bank[region, :, ch].T
                key = f'basis_{part}_{ch}'
                buffer(key, basis @ values)
                extra[region, :, ch] = (correction @ values).T
                self.specs.append((region, ch, kind, key))
        buffer('extra', extra)

    def coefficients(self, x):
        z = ((x[:, :, 2:].flatten(1)-self.xm) @ self.proj).clamp(-6., 6.)
        ext = torch.cat((torch.ones_like(z[:, :1]), z), 1)
        phi = ext[:, self.tri].prod(1)
        return phi @ self.trend + self.scale * self.branch(z)

    def _anchor_field(self, coef, bank):
        return bank[:1] + (coef @ bank[1:].flatten(1)).reshape(-1, *bank.shape[1:])

    def _at_probes(self, coef, idx):
        pred = self.mean + (coef @ self.modes.flatten(1)).reshape(-1, *self.mean.shape)
        return pred.gather(1, idx.unsqueeze(-1).expand(-1, -1, self.dout))

    def forward(self, x, q, ctx=None):
        coef = self.coefficients(x)
        d2 = _sq(q, self.anchors)
        pred = _idw(d2) @ self._anchor_field(coef, self.extra)
        if self.simple:
            return pred
        poly = torch.cat((torch.ones_like(q[:, :, :1]), q), -1)
        codes = torch.cat((torch.ones_like(coef[:, :1]), coef), 1)
        updates = [torch.zeros_like(pred[..., 0])] * self.dout
        kernels = {}
        for region, ch, kind, key in self.specs:
            if kind not in kernels:
                kernels[kind] = torch.cat((_kernel(d2, kind, torch), poly), -1)
            w = codes[:, region] @ getattr(self, key).T
            updates[ch] = updates[ch] + (kernels[kind] @ w.unsqueeze(-1)).squeeze(-1)
        out = pred + torch.stack(updates, -1)
        # Avoid cancellation at exact coincidences in a smooth radial basis.
        minimum, idx = d2.min(-1)
        return torch.where((minimum==0).unsqueeze(-1), self._at_probes(coef,idx), out)

    def loss(self, x, q, ctx, y):
        # All train queries are observed source probes. Index directly, allowing
        # shuffled subsets and giving exactly the same branch objective to IDW.
        coef = self.coefficients(x)
        idx = _sq(q, self.anchors).argmin(-1)
        err = self._at_probes(coef, idx)-y
        return err.square().mean() / self.scale.square().sum().clamp_min(1.e-12) * self.mean.numel()
