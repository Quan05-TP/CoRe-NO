"""A common continuous background field for ordered external observations.

The source mean is a fixed affine trend plus local interpolation of deviations.
A trainable factorization adds condition-specific low-order, smooth and local
terms. All preprocessing is fitted on permitted source training values only.
"""
import numpy as np
import torch
from torch import nn


def _centers(train):
    """Pool measurements into occupied bins if the observation layout varies."""
    q = np.asarray(train.q, dtype=np.float64)
    y = (np.asarray(train.y, dtype=np.float64)-train.ym)/train.ys
    if q.ndim == 2:
        q = np.broadcast_to(q, y.shape[:2]+(2,))
    if train.mask is not None:
        q, y = q[train.mask], y[train.mask]
    q, y = q.reshape(-1, 2), y.reshape(-1, train.dout)
    if not (len(q) and np.isfinite(q).all() and np.isfinite(y).all()):
        raise ValueError('invalid or empty training probes')
    p, ids = np.unique(q, axis=0, return_inverse=True)
    if len(p) > 96:
        # Discretize only the bank of centers. A prediction is still continuous.
        fraction = (q-q.min(0))/np.maximum(np.ptp(q, axis=0), 1.e-7)
        bins = 9 if np.all(np.ptp(q, axis=0) > 1.e-7) else 24
        _, ids = np.unique(np.minimum((fraction*bins).astype(int), bins-1),
                           axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    count = np.bincount(ids)

    def pool(rows):
        return np.stack([np.bincount(ids, v)/count for v in rows.T], axis=1)

    p, mean = pool(q), pool(y)
    # A damped fit avoids imposing a linear extrapolation on noisy channels.
    h = np.column_stack([np.ones(len(q)), 2*q-1])
    affine = np.linalg.solve(h.T@h + np.diag([0., .015, .015])*len(h), h.T@y)
    residual = mean - np.column_stack([np.ones(len(p)), 2*p-1]) @ affine
    scale = np.maximum(np.sqrt(np.mean((y-mean[ids])**2, axis=0)), .05)
    return p, residual, affine, scale


def _summary_matrix(n):
    """Constant, multiscale recent histories and equal-time block averages."""
    windows = [(0, n)]
    k = 1
    while k < n:
        windows.append((n-k, n))
        k *= 2
    for ix in np.array_split(np.arange(n), min(n, 8)):
        windows.append((ix[0], ix[-1]+1))
    pool = np.zeros((len(windows), n), np.float32)
    for w, (lo, hi) in zip(pool, windows):
        w[lo:hi] = 1/(hi-lo)
    return pool


def _lift(q):
    """Low-frequency coordinate features with smooth center and edge distances."""
    z = q*2 - 1
    r2 = (z*z).sum(-1, keepdim=True)
    angle = torch.pi*z
    return torch.cat((z, z.square(), z[..., :1]*z[..., 1:], r2, (r2+1.e-5).sqrt(),
                      (z*3).cosh()/10, angle.cos(), angle.sin()), -1)


class Anchor(nn.Module):
    """Train on sparse labels with a fixed token ordering across examples.

    x comes from View.observations and q uses unstandardized domain coordinates.
    response=False masks measured responses before every driver encoding.
    """
    def __init__(self, train, width=64, response=True):
        super().__init__()
        if train.name != 'train':
            raise ValueError('requires a training view')
        self.dout = train.dout
        self.response = bool(response)
        self.response_index = {'AR': 8, 'AA': 8, 'AG': 8, 'CH': 9}.get(train.task)
        n, d = train.x.shape[1:]
        if self.response_index is not None and self.response_index >= d:
            raise ValueError('missing response channel')
        self.token_shape = (n, d)
        self.width = width

        def buffer(key, a):
            self.register_buffer(key, torch.tensor(a, dtype=torch.float32))

        for key, a in zip(('points', 'offset', 'affine', 'scale'), _centers(train)):
            buffer(key, a)

        # Normalize each token across instances. A thermal response can be
        # almost constant across cases despite a strong within-case trend.
        x = train.observations(slice(None)).astype(np.float64)
        if not self.response and self.response_index is not None:
            x[..., self.response_index] = 0.
        m = x.mean(0)
        s = x.std(0)
        s[s < 1.e-6] = 1.
        buffer('center', m)
        buffer('spread', s)
        pool = _summary_matrix(n)
        buffer('pool', pool)
        stats = d*(len(pool)+1)
        self.summary = nn.Sequential(nn.Linear(stats, width), nn.SiLU(),
                                     nn.Linear(width, width))
        # Preserve high-frequency and sparse localized changes that an
        # averaged summary can miss. Token coordinates are in fixed order.
        self.detail = nn.Sequential(nn.Linear(n*d, width, bias=False), nn.SiLU(),
                                    nn.Linear(width, width, bias=False))
        self.mix = nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width))
        self.trunk = nn.Sequential(nn.Linear(13, width), nn.SiLU(),
                                   nn.Linear(width, width), nn.SiLU(),
                                   nn.Linear(width, width))
        self.read = nn.Linear(width, self.dout*(3+width+len(self.points)))
        self.bias = nn.Linear(width, self.dout, bias=False)

    def features(self, x):
        if x.shape[1:] != self.token_shape:
            raise ValueError('unexpected driver layout')
        if not self.response and self.response_index is not None:
            x = x.clone()
            x[..., self.response_index] = 0.
        x = ((x-self.center)/self.spread).clamp(-8., 8.)
        summary = torch.cat(((self.pool@x).flatten(1), x.std(1, unbiased=False)), 1)
        h = self.summary(summary) + .25*self.detail(x.flatten(1))
        return h + self.mix(h)

    def forward(self, x, q, ctx=None):
        h = self.features(x)
        coef = self.read(h).view(len(h), self.dout, -1).transpose(1, 2)
        linear, smooth, local = coef.split((3, self.width, len(self.points)), 1)
        poly = torch.cat((torch.ones_like(q[..., :1]), 2*q-1), -1)
        dist = (q.unsqueeze(2)-self.points).square().sum(-1)
        weights = (dist+1.e-10).reciprocal()
        weights = weights / weights.sum(-1, keepdim=True)
        trend = poly @ self.affine + weights @ self.offset
        phi = self.trunk(_lift(q))
        # The bank has no query-dependent centering or normalization.
        delta = (poly @ linear + weights @ local + self.bias(phi)
                 + (phi @ smooth) / self.width**.5)
        return trend + self.scale*delta
