"""Sparse exterior to interior extension on the normalized square.

The predictor never sees a target label. After supervised mode detection on the
reference panel, each spatial candidate omits the calibration site and driver
fits omit the calibration object. This internal loss is not a held-out estimate.
"""
import numpy as np
from .kernel import system
from .hxldc_operator import spatial, wall_channels
from .continuation import optimize

STEPS = 320


def sites(s, z, history):
    n, m, c = s["y"].shape
    if "y" in z or np.size(z["sy"]) or np.size(z["sx"]):
        raise ValueError("expected zero target observations")
    if not all(d['xm'].all() for d in (s, z)) or not np.all(s['w'] > 0):
        raise ValueError("expected complete external histories and compact sites")
    x = np.vstack([d["x"][:, :, 2:].astype(float) for d in (s, z)])
    end = x[:, -1]
    end = np.where(end[:n].std(0) > 1.e-5, end, x.mean(1))
    if history:
        # A short finite difference captures a delayed response without
        # assuming a channel is a velocity or that derivatives are available.
        lag = max(1, int(round(x.shape[1] / 6)))
        end = np.column_stack([end, x[:, -1] - x[:, -1-lag]])
    sd = end[:n].std(0)
    d = ((end - end[:n].mean(0)) / sd.clip(1.e-6))[:, sd > 1.e-5]
    d = np.column_stack((np.ones(len(d)), d/np.sqrt(max(1, d.shape[1]))))
    q, inv = np.unique(s["q"].reshape(-1, 2), axis=0, return_inverse=True)
    inv = inv.reshape(n, m)
    bank = []
    fitted = {}
    for j in range(len(q)):
        rows, cols = np.nonzero(inv == j)
        if len(rows) < 4 or len(set(rows)) != len(rows):
            raise ValueError("expected at least four independent references per covered site")
        y = s["y"][rows, cols].astype(float)
        key = tuple(rows)
        if key not in fitted:
            g = (d @ d[rows].T)**2
            lo, pr = system(g[rows], g, .01)
            pr[rows] = lo
            fitted[key] = pr
        mean = np.broadcast_to(y.mean(0), (len(x), c)).copy()
        mean[rows] = (y.sum(0) - y) / (len(rows)-1)
        bank.append(np.stack([mean, fitted[key] @ y]))
    return q, inv, np.stack(bank, axis=2)


def profiles(q, r, smooth=False):
    """Smooth radial and center-vanishing modes. No channel names or labels."""
    x = np.linalg.norm(np.asarray(q, float) - .5, axis=1)/.25
    u = np.linalg.norm(np.asarray(r, float) - .5, axis=1)/.25
    cal = []
    query = []
    for width in (1.15, 1.35, 1.6, 1.9, 2.2):
        w = np.exp(-np.minimum((x/width)**6, 25.))
        family = [(0,), (1,), (0, 2), (0, 1), (0, 3), (.75,)]
        if smooth:
            family = [(0,), (0, 1.5), (0, 2), (0, 2.5), (0, 3), (0, 4)]
        for powers in family:
            X = np.column_stack([x**p for p in powers])
            U = np.column_stack([u**p for p in powers])
            T = X.T * w
            reg = np.eye(len(powers)) * .01
            if powers[0] == 0:
                reg[0, 0] = 0.
            smoother = np.linalg.solve(T @ X + reg, T)
            A = U @ smoother
            B = X @ smoother
            leverage = B.diagonal().copy()
            np.fill_diagonal(B, 0.)
            B /= (1. - leverage[:, None]).clip(1.e-10)
            query.append(A)
            cal.append(B)
    return np.stack(cal), np.stack(query)


def orders(s, inv):
    """Detect first-order amplitudes by a quadratic companion at fixed sites."""
    y = s["y"].astype(float)
    d = np.linalg.norm(s["q"]-.5, axis=-1)
    w = np.exp(-np.minimum((d/.32)**6, 25.))
    logy = np.log(np.abs(y).clip(1.e-12))
    for j in range(1+inv.max()):
        logy[inv == j] -= logy[inv == j].mean(axis=0)
    cov = np.einsum('nl,nlc,nld->cd', w, logy, logy)
    slope = cov / cov.diagonal()[:, None].clip(1.e-14)
    paired = (slope * slope.T > .93) & (slope > 1.5) & (slope < 2.5)
    return paired.any(1).astype(float)


def one_sided(q):
    """A missing side precludes interpolation near the center in that direction."""
    a = np.asarray(q).reshape(-1, 2)
    return bool(np.any((a.min(0) >= .5) | (a.max(0) <= .5)))


def predict(s, z, history=False, profile=False, split=False, inner=False, mode='none'):
    n = len(s["q"])
    q, inv, v = sites(s, z, history)
    r = z["q"][0]
    if not np.all(z["q"] == r):
        raise ValueError("expected a shared query grid")
    if profile == 'auto':
        profile = one_sided(q)
    B, A = profiles(q, r, mode != 'none') if profile else spatial(q, r, 0, False, False)
    y = s["y"].astype(float)
    scale = y.std((0, 1)).clip(1.e-7)
    power = np.zeros(y.shape[-1])
    if mode == 'pair':
        power = orders(s, inv)
    elif mode == 'pilot':
        power[-1] = 1.
    elif mode not in ('none', 'smooth'):
        raise ValueError(mode)
    x = (np.linalg.norm(q.astype(float)-.5, axis=1)/.25)[:, None] ** power
    u = (np.linalg.norm(r.astype(float)-.5, axis=1)/.25)[:, None] ** power
    if np.min(x) == 0:
        raise ValueError("expected reference sites outside the core")
    v /= x
    w = s["w"]
    if inner:
        d = np.linalg.norm(s["q"]-.5, axis=-1)
        w = w * np.exp(-np.minimum((d/.32)**6, 25.))
        w = w / w.sum(1, keepdims=True)
    train = np.einsum("frs,dnsc->dfnrc", B, v[:, :n], optimize=True)
    train = train[:, :, np.arange(n)[:, None], inv, :] * x[inv]
    if split:
        # Two independent 30-component fits, half the steps each. Keep the
        # reference spatial mean separate from departure caused by the driver.
        static = v[0, np.arange(n)[:, None], inv] * x[inv]
        fields = [train[0], train[1] - train[0]]
        targets = [static, y-static]
        coef = np.stack([optimize((p/scale)[:, None], None, t/scale, w,
                                  'stack', STEPS//2) for p, t in zip(fields, targets)])
        v[1] -= v[0]
    else:
        train = train.reshape((-1,) + y.shape)
        coef = optimize((train/scale)[:, None], None, y/scale, w, 'stack', STEPS)
        coef = coef.reshape(2, len(A), -1)
    matrix = np.einsum("dfc,frs->drsc", coef, A)
    field = np.einsum("drsc,dnsc->nrc", matrix, v[:, n:])
    return np.where(wall_channels(s, r), 0., field*u)
