"""Fixed source-only geometric extension for the LDC and HX annuli.

All constants were fixed after masking *source probes*, without observing
the central field. These are task-specific priors, not PDE identities.
No query cloud statistics, target responses or target fitting are used.
"""
from itertools import combinations_with_replacement

import numpy as np


def _radius(a):
    return np.linalg.norm(a - .5, axis=1)


def _drivers(x, task):
    """Summarize the normalized boundary histories or wall/inlet signals."""
    if task == 'HX':
        return np.column_stack((x[:, :, 2].max(1), x[:, 0, 3], x[:, 0, 4]))
    lid = x[:, :, 2]
    windows = (1, 3, 7, 14, 30, 60, 90)
    return np.column_stack([lid[:, -k:].mean(1) for k in windows] + [lid.std(1)])


def _cavity(a, q):
    """A local rotating core, in original units and storage channel order.

    Pressure and a second quadratic-in-drive response have free intercepts
    and curvature. The final, speed-like scalar has finite angular rate.
    The data contain no two-component velocity for a 2-D divergence loss.
    """
    r, R = _radius(a), _radius(q)
    w = np.exp((r.min()**2 - r**2) / .20**2)
    w /= w.sum()
    mu = w @ (r*r)
    z = r*r - mu
    var = w @ (z*z)
    # A single ring identifies the intercept but cannot identify curvature.
    smooth = w + np.outer(R*R - mu, w*z) / max(var, 1.e-10)
    speed = np.outer(R, w/r)
    return np.stack((smooth, smooth, speed))


def _exchanger(a, q, wall):
    """Reflection priors in the bulk of a finned circular section.

    Reflection is across q[1]=1/2. The first stored transverse response
    changes sign. The other three channels are approximately even. A
    narrow no-slip layer avoids spreading zero wall speeds across the bulk.
    """
    bulk = a[~wall]
    reflected = bulk.copy()
    reflected[:, 1] = 1. - reflected[:, 1]
    n = len(bulk)
    weights = np.zeros((4, len(q), len(a)))
    scales = ((.20, .20), (.15, .20), (.20, .15), (.20, .15))
    for ch, (sign, ell) in enumerate(zip((1, -1, 1, 1), scales)):
        def gram(u, v):
            delta = (u[:, None] - v) / ell
            return np.exp(-.5 * (delta**2).sum(-1))

        def kernel(u):
            return gram(u, bulk) + sign * gram(u, reflected)

        W = np.linalg.solve(kernel(bulk) + .06*np.eye(n), kernel(q).T).T
        if sign > 0:
            # Center on the bulk mean. Odd responses are centered on zero.
            W += (1. - W.sum(axis=1, keepdims=True)) / n
        weights[ch][:, ~wall] = W
    return weights


class Geometry:
    """Cubic driver response followed by a frozen spatial map.

    Pass an episodes.View for the permitted training annulus. predict takes
    train-standardized observations and shared normalized query coordinates,
    and returns standardized predictions. The geometric fit uses physical
    response units so that e.g. zero velocity means zero in the raw field.
    """
    def __init__(self, train):
        if train.name != 'train' or train.task not in ('LDC', 'HX'):
            raise ValueError('Geometry requires the LDC or HX training annulus')
        self.task = train.task
        a = np.array(train.q, dtype=np.float64, copy=True)
        if (a.ndim != 2 or a.shape[1] != 2 or train.mask is not None
                or len(a) < 4 or len(np.unique(a, axis=0)) != len(a)
                or not np.isfinite(a).all() or np.any((a < 0.) | (a > 1.))
                or np.any(np.max(np.abs(a-.5), axis=1) <= np.sqrt(.2)/2)):
            raise ValueError('need distinct, fixed exterior probes')
        self.anchors = a
        self.dout = 3 if self.task == 'LDC' else 4
        self.din = 3 if self.task == 'LDC' else 5
        x = np.asarray(train.observations(slice(None)), dtype=np.float64)
        y = np.asarray(train.y, dtype=np.float64)
        self.ym = np.array(train.ym, dtype=np.float64, copy=True)
        self.ys = np.array(train.ys, dtype=np.float64, copy=True)
        if (x.ndim != 3 or x.shape[2] != self.din or not len(x) or not x.shape[1]
                or y.shape != (len(x), len(a), self.dout)
                or self.ys.shape != (self.dout,) or self.ym.shape != (self.dout,)
                or not all(np.isfinite(t).all() for t in (x, y, self.ys, self.ym))
                or (self.ys <= 0.).any()):
            raise ValueError('invalid training channels or normalization')
        self.tokens = x.shape[1:]
        z = _drivers(x, self.task)
        self.center = z.mean(axis=0)
        self.scale = np.maximum(z.std(axis=0), 1.e-7)
        self.triples = np.array(list(combinations_with_replacement(range(z.shape[1]+1), 3)))
        phi = self._features(z)
        penalty = .1 * np.eye(phi.shape[1])
        penalty[0, 0] = 0.
        self.coef = np.linalg.solve(phi.T @ phi + penalty, phi.T @ y.reshape(len(y), -1))
        if self.task == 'HX':
            r = _radius(a)
            self.wall = np.all(y[:, :, 1:] == 0., axis=(0, 2)) & (np.abs(r-.5) < .003)
            if (~self.wall).sum() < 4:
                raise ValueError('insufficient bulk probes')
            self.layer = None
            if self.wall.any() and r[self.wall].min() > r[~self.wall].max():
                self.layer = (r[~self.wall].max(), r[self.wall].min())

        # A compact residual leaves the large-scale continuation intact
        # beyond one source spacing and interpolates predicted probe values.
        dist = np.linalg.norm(a[:, None]-a, axis=2)
        np.fill_diagonal(dist, np.inf)
        self.spacing = dist.min()
        self.residual = np.eye(len(a))[None] - self._bulk(a)

    def _features(self, z):
        t = (z - self.center) / self.scale
        return np.column_stack((np.ones(len(t)), t))[:, self.triples].prod(-1)

    def _bulk(self, q):
        if self.task == 'LDC':
            return _cavity(self.anchors, q)
        return _exchanger(self.anchors, q, self.wall)

    def _weights(self, q):
        t = np.linalg.norm(q[:, None] - self.anchors, axis=2) / self.spacing
        compact = np.maximum(1.-t, 0.)**4 * (1.+4.*t)
        W = self._bulk(q) + compact @ self.residual
        if self.task == 'HX' and self.layer is not None:
            ri, ro = self.layer
            z = np.clip((ro - _radius(q)) / (ro - ri), 0., 1.)
            W[1:] *= (z*z*(3.-2.*z))[None, :, None]
        return W

    def predict(self, x, q):
        x, q = np.asarray(x, dtype=np.float64), np.asarray(q, dtype=np.float64)
        if (x.ndim != 3 or x.shape[1:] != self.tokens or q.ndim != 2 or q.shape[1] != 2
                or not np.isfinite(x).all() or not np.isfinite(q).all()):
            raise ValueError('need normalized observations and shared 2-D coordinates')
        phi = self._features(_drivers(x, self.task))
        probes = (phi @ self.coef).reshape(len(x), len(self.anchors), self.dout)
        W = self._weights(q)
        result = np.empty((len(x), len(q), self.dout), dtype=np.float32)
        for c in range(self.dout):
            field = probes[:, :, c] @ W[c].T
            if self.task == 'LDC' and c in (1, 2):
                np.maximum(field, 0., out=field)
            result[:, :, c] = (field - self.ym[c]) / self.ys[c]
        return result
