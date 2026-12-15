"""Paired changes for source-only grids and lake profiles.

No intervention IDs are recorded in these three data sets. We match different
drivers within a geometry (LDC, HX) or a station and lake (LK). The resulting
contrasts are observational and cannot identify a causal response. Test-time
prediction needs only one external record and arbitrary query coordinates.

The two arms use the same samples, basis, trend, network and arithmetic. Only
the multiplier of the matched change loss differs. No screen uses test data.
"""
from itertools import combinations_with_replacement

import numpy as np
import torch
from torch import nn


def _source(tr):
    if tr.name != 'train' or tr.task not in ('LDC', 'HX', 'LK') or tr.mask is not None:
        raise ValueError('need unpadded, permitted source training observations')
    if tr.n < 2 or len(tr.y) != tr.n or not np.all(tr.ys > 0):
        raise ValueError('invalid source sizes or scales')
    if tr.task == 'LK':
        if tr.stations is None or tr.q.ndim != 3 or tr.x.shape[-1] != 11:
            raise ValueError('lake station, depth and weather records required')
    elif tr.q.ndim != 2 or len(tr.q)<2 or len(np.unique(tr.q, axis=0)) != len(tr.q):
        raise ValueError('fixed, distinct probes required')


def _controls(task, x):
    if task == 'LK':
        return None, x[:, -14:, 2].mean(1)
    if task == 'LDC':
        # Similar early trajectory and a distinct recent lid command.
        stop = max(1, x.shape[1]*2//3)
        nuisance = np.column_stack([z.mean(1) for z in np.array_split(
            x[:, :stop, 2], min(6, stop), axis=1)])
        drive = x[:, stop:, 2].mean(1) if stop < x.shape[1] else x[:, -1, 2]
    else:
        # Vary the first inlet scalar at similar flux and second inlet scalar.
        nuisance = np.column_stack((x[:, :, 2].max(1), x[:, 0, 4]))
        drive = x[:, 0, 3]
    return (nuisance-nuisance.mean(0))/np.maximum(nuisance.std(0), 1.e-6), drive


def _matching(tr, x):
    """Eight input-only neighbours per index, with replacement in small strata."""
    n = tr.n
    k = min(n - 1, 8)
    z, drive = _controls(tr.task, x)
    if tr.task == 'LK':
        # If an observation has no station mate it still supervises absolute
        # prediction. Its other batch member is not used as a change label.
        pool = np.repeat(((np.arange(n)+1) % n)[:, None], k, axis=1)
        valid = np.zeros(n, dtype=bool)
        groups = {}
        for i, key in enumerate(zip(tr.groups, tr.stations)):
            groups.setdefault(key, []).append(i)
        for group in groups.values():
            ids = np.asarray(group)
            if len(ids) < 2:
                continue
            depths = tr.q[ids, :, 1]
            for i in ids:
                # Only exact physical-depth matches can supervise a change.
                overlap = (depths[:, :, None] == tr.q[i, :, 1]).sum(axis=(1, 2))
                delta = np.abs(drive[ids] - drive[i])
                select = np.flatnonzero((overlap > 0) & (delta > 1.e-5))
                if not len(select):
                    continue
                quality = overlap[select] + .5*np.minimum(delta[select], 1.)
                keep = select[np.argsort(-quality, kind='stable')[:k]]
                pool[i] = np.resize(ids[keep], k)
                valid[i] = True
        return pool, valid

    norm = np.square(z).sum(1)
    pool = np.empty((n, k), dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    for i in range(0, n, 256):
        ids = np.arange(i, min(i+256, n))
        d = norm[ids, None] + norm[None] - 2*z[ids] @ z.T
        change = np.abs(drive[ids, None] - drive)
        d[change < max(.2*float(drive.std()), 1.e-6)] = np.inf
        order = np.argsort(d, axis=1, kind='stable')[:, :k]
        counts = np.isfinite(np.take_along_axis(d, order, axis=1)).sum(1)
        valid[ids] = counts > 0
        pool[ids] = np.take_along_axis(order, np.arange(k) % np.maximum(counts[:, None], 1), axis=1)
    pool[~valid] = (np.flatnonzero(~valid)[:, None]+1) % n
    return pool, valid


def audit_validation(va):
    """Validate input-only matches in the sparse validation fold.

    Count distinct undirected edges once. Edges share endpoints and are not
    independent samples. Validation matches never affect fitting or scoring.
    """
    if (va.name != 'val' or va.task not in ('LK', 'LDC', 'HX') or va.n < 2
            or va.mask is not None):
        raise ValueError('requires an unpadded validation fold')
    x = va.observations(slice(None))
    pool, valid = _matching(va, x)
    z, drive = _controls(va.task, x)
    i = np.repeat(np.flatnonzero(valid), pool.shape[1])
    edges = np.column_stack((i, pool[valid].ravel()))
    i, j = np.unique(np.sort(edges, axis=1), axis=0).T
    info = dict(cases=int(va.n), eligible=int(valid.sum()), edges=int(len(i)),
                causal=False, overlapping_edges=True)
    if not len(i):
        return info
    delta = np.abs(drive[i]-drive[j])
    if np.any(i == j) or not np.all(delta > 0.):
        raise ValueError('non-distinct drivers in matched set')
    info['median_abs_drive_change'] = float(np.median(delta))
    if va.task == 'LK':
        common = (va.q[i, :, None] == va.q[j, None]).all(-1).sum((1, 2))
        if (not np.all(common > 0) or np.any(va.stations[i] != va.stations[j])
                or np.any(va.groups[i] != va.groups[j])):
            raise ValueError('lake, station or depth mismatch')
        info.update(common_depths=int(common.sum()), lakes=int(len(set(va.groups[i]))))
    else:
        info.update(common_probes=int(len(va.q)),
                    nuisance_rms=float(np.mean((z[i]-z[j])**2)**.5))
    return info


class _Sampler:
    def __init__(self, tr):
        _source(tr)
        self.x = tr.observations(slice(None))
        self.y = (tr.y-tr.ym)/tr.ys
        self.q = tr.q
        self.pool, self.valid = _matching(tr, self.x)
        self.prob = None
        if tr.task == 'LK':
            # Temper repeated records toward the lake-balanced scoring unit.
            _, pos, counts = np.unique(tr.groups, return_inverse=True, return_counts=True)
            mass = counts[pos]**(-.5)
            self.prob = mass/mass.sum()
        self.info = dict(kind='observational_matched_changes', causal=False,
                         source_cases=int(tr.n), eligible=int(self.valid.sum()),
                         neighbours=int(self.pool.shape[1]), anchors=int(tr.q.shape[-2]),
                         conditioning={'LDC':'early lid history', 'HX':'flux and second inlet scalar',
                                       'LK':'same lake, station and exact depth'}[tr.task])

    def batch(self, rng, batch, device):
        if batch <= 0 or batch % 2:
            raise ValueError('pair batches must be positive and even')
        left = rng.choice(len(self.pool), batch//2, p=self.prob)
        right = self.pool[left, rng.integers(self.pool.shape[1], size=len(left))]
        ids = np.column_stack((left, right)).ravel()
        if self.q.ndim == 3:
            q = self.q[ids]
            pairs = (q[::2, :, None] == q[1::2, None]).all(-1)
            pairs = pairs & self.valid[left, None, None]
        else:
            q = np.broadcast_to(self.q, (batch, *self.q.shape)).copy()
            pairs = self.valid[left, None, None]
        return tuple(torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=torch.float32)
                     for a in (self.x[ids], q, pairs, self.y[ids]))


def sampler(tr):
    return _Sampler(tr)


class _Change(nn.Module):
    def __init__(self, paired):
        super().__init__()
        self.paired = bool(paired)

    def loss(self, x, q, ctx, y):
        residual = self.train_prediction(x, q) - y
        if self.task == 'LK':
            diff = residual[::2, :, None, 0] - residual[1::2, None, :, 0]
        else:
            diff = residual[::2]-residual[1::2]
        # Normalize by observed matches, including only genuine overlaps for LK.
        n = ctx.expand_as(diff).sum().clamp_min(1.)
        change = (ctx * diff.square()).sum()/(2.*n)
        return (residual.square().mean() + float(self.paired)*change) / self.loss_scale


def _drive(x, task):
    if task == 'HX':
        return torch.stack((x[:, :, 2].amax(1), x[:, 0, 3], x[:, 0, 4]), 1)
    lid = x[:, :, 2]
    means = [lid[:, -k:].mean(1) for k in (1, 3, 7, 14, 30, 60, 90)]
    return torch.stack(means+[lid.std(1, unbiased=False)], 1)


def _core_basis(q, speed):
    # A local fourfold harmonic on the square cavity. Speed has a finite
    # angular rate. Scalars have a free central value. Both allow tilt.
    x, y = ((q-.5)*4).unbind(-1)
    r2 = x.square()+y.square()
    one = torch.ones_like(r2)
    r = r2.sqrt() if speed else one
    cos4 = r2.square()-8*(x*y).square()
    sin4 = 4*x*y*(x.square()-y.square())
    d = r.clamp_min(1.e-8)
    return torch.stack((r, r2*r, x, y, cos4/d, sin4/d), -1)


class _Grid(_Change):
    """Cubic mean response, a learned residual and a shared spatial prior."""
    def __init__(self, tr, width, paired):
        super().__init__(paired)
        self.task = tr.task
        def save(name, a):
            self.register_buffer(name, torch.as_tensor(a, dtype=torch.float32))
        save('anchors', tr.q)
        save('offset', tr.ym/tr.ys)
        spacing = np.square(tr.q[:, None]-tr.q).sum(-1)
        np.fill_diagonal(spacing, np.inf)
        save('local_radius2', .25*spacing.min())
        z = _drive(torch.as_tensor(tr.observations(slice(None)), dtype=torch.double),
                   self.task).numpy()
        mu, sd = z.mean(0), np.maximum(z.std(0), 1.e-6)
        save('mu', mu)
        save('sd', sd)
        z = (z-mu)/sd
        tri = np.array(list(combinations_with_replacement(range(z.shape[1]+1), 3)))
        self.register_buffer('tri', torch.tensor(tri.T.copy(), dtype=torch.long))
        phi = np.column_stack((np.ones(len(z)), z))[:, tri].prod(-1)
        target = ((tr.y.astype('f8')-tr.ym)/tr.ys).reshape(tr.n, -1)
        regularizer = .1*np.eye(phi.shape[1])
        regularizer[0, 0] = 0.
        trend = np.linalg.solve(phi.T @ phi+regularizer, phi.T @ target)
        residual = target - phi @ trend
        save('trend', trend)
        save('scale', np.maximum(residual.std(0), 1.e-6))
        self.loss_scale = max(float(np.mean(residual**2)), 1.e-10)
        self.branch = nn.Sequential(nn.Linear(z.shape[1], width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU(),
                                    nn.Linear(width, target.shape[-1]))
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)
        if self.task == 'LDC':
            a = self.anchors.double()
            r2 = (a-.5).square().sum(1)
            w = ((r2.min()-r2)/.16**2).exp()
            for name, speed in [('smooth', False), ('rotation', True)]:
                design = _core_basis(a, speed)
                gram = design.T*w
                projection = torch.linalg.solve(gram @ design + 1.e-5*torch.eye(6), gram)
                save(name, projection)
        else:
            r = np.linalg.norm(tr.q-.5, axis=1)
            wall = np.all(tr.y[:, :, 1:] == 0., axis=(0, 2)) & (np.abs(r-.5)<.003)
            if wall.all():
                raise ValueError('no bulk probes')
            save('bulk', ~wall)
            save('sign', [1., -1., 1., 1.])

    def train_prediction(self, x, q):
        # The sampler always returns the complete training probes in order.
        z = ((_drive(x, self.task)-self.mu)/self.sd).clamp(-6., 6.)
        phi = torch.cat((torch.ones_like(z[:, :1]), z), 1)[:, self.tri].prod(1)
        probes = phi @ self.trend + self.scale*self.branch(z)
        return probes.reshape(len(x), len(self.anchors), -1)

    def forward(self, x, q, ctx=None):
        values = self.train_prediction(x, q)
        raw = values+self.offset
        distance = (q.unsqueeze(-2)-self.anchors).square().sum(-1)
        if self.task == 'LDC':
            scalar = (_core_basis(q, False) @ self.smooth) @ raw[..., :2]
            speed = (_core_basis(q, True) @ self.rotation) @ raw[..., 2:]
            out = torch.cat((scalar[..., :1], scalar[..., 1:].clamp_min(0.),
                             speed.clamp_min(0.)), -1)
        else:
            # Bulk-only inverse-distance interpolation with reflected probes
            # across the section and odd parity of the transverse component.
            mirror = torch.stack((q[..., 0], 1.-q[..., 1]), -1)
            reflected = (mirror.unsqueeze(-2)-self.anchors).square().sum(-1)
            a = (distance+1.e-10).pow(-1.5)*self.bulk
            b = (reflected+1.e-10).pow(-1.5)*self.bulk
            out = (a @ raw + (b @ raw)*self.sign)/(a+b).sum(-1, keepdim=True)
        # Disjoint compact supports retain a continuous cardinal fit at the
        # probes while leaving the interior continuation unchanged farther in.
        d, idx = distance.min(-1)
        at = values.gather(1, idx.unsqueeze(-1).expand(-1, -1, values.shape[-1]))
        taper = (1.-d/self.local_radius2).clamp_min(0.).square().unsqueeze(-1)
        return (out-self.offset)*(1.-taper)+at*taper


class _Lake(_Change):
    """Weather-conditioned mixed and deep temperature with a smooth transition."""
    def __init__(self, tr, width, paired):
        super().__init__(paired)
        self.task = tr.task
        self.loss_scale = 1.
        for key in ('xm', 'xs', 'ym', 'ys'):
            self.register_buffer(key, torch.tensor(getattr(tr, key), dtype=torch.float32))
        self.head = nn.Sequential(nn.Linear(15, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 4))

    def forward(self, x, q, ctx=None):
        # Use the identical 90 prior daily tokens in both arms. No station ID,
        # target temperatures or target depth-distribution statistics.
        v = x*self.xs+self.xm
        t = x[..., 2]
        wind = v[..., 3:5].square().sum(-1).sqrt()
        lat = v[:, -1, 8].abs()
        features = torch.stack(
            [t[:, -k:].mean(1) for k in (3, 10, 30, 60, 90)]
            + [wind[:, -k:].mean(1)/4.-1. for k in (7, 30, 90)]
            + [x[:, -k:, 5].mean(1) for k in (30, 90)]
            + [v[:, -1, 6], v[:, -1, 7], (lat-40.)/15., x[:, -1, 10],
               x[:, :, 2].std(1, unbiased=False)], 1)
        surface, bottom, transition, width = self.head(features.clamp(-3., 3.)).unbind(1)
        top = v[:, -10:, 2].mean(1).clamp_min(-2.) + 2. + self.ys*surface
        # 4 degrees Celsius is a soft reference for the lower water layer.
        # The fraction can approach one for weakly stratified lakes.
        fraction = (bottom + (37.-lat)/8.).sigmoid()
        deep = 4. + (top-4.)*fraction
        center = 2. + 13.*transition.sigmoid()
        spread = .5 + 4.*width.sigmoid()
        depth = 10.*q[..., 1]/(1.-q[..., 1]).clamp_min(.01)
        mix = ((depth-center[:, None])/spread[:, None]).sigmoid()
        profile = top[:, None] + mix*(deep-top)[:, None]
        return ((profile-self.ym)/self.ys).unsqueeze(-1)

    train_prediction = forward


def build(tr, width, paired):
    _source(tr)
    return (_Lake if tr.task == 'LK' else _Grid)(tr, width, paired)
