"""HX train-only annular extrapolation with a mobile pressure mode.

The localized mode is a signed finite-rank covariance feature. It is a
prior about possible pressure shapes, not an assumption that a full 3-D
flow or the location of a vortex is identified by an exterior ring.
"""
from itertools import product

import numpy as np

from .continuation import optimize
from .hxldc_operator import driver_fit


SPECS = tuple(product((-.30, -.15, 0., .15, .30), (.18, .24, .30), ("bell", "tail")))
PRIMARY = "annulus"


def basis(a, spec, mode=True):
    """Coordinates are centered, measured in units of the disk radius."""
    x, y = a.T
    ctr, scale, family = spec
    phi = [np.ones(len(x)), .5*x, .35*x*x, .35*y*y]
    if mode:
        d = ((x-ctr)**2+y*y)/(scale**2)
        peak = np.exp(-.5*d) if family == "bell" else 1./(1.+d)
        phi.append(2.*peak)
    return np.column_stack(phi)


def pressure(a, b, mode=True):
    """Batched linear maps from visible reference sites to query sites."""
    specs = SPECS if mode else SPECS[:1]
    X = np.stack([basis(a, spec, mode) for spec in specs])
    Z = np.stack([basis(b, spec, mode) for spec in specs])
    eye = np.eye(X.shape[-1])
    eye[0, 0] = 0.
    XT = X.transpose(0, 2, 1)
    maps = Z @ np.linalg.solve(XT@X + .04*eye, XT)
    return np.broadcast_to(maps, (len(SPECS), len(b), len(a)))


def velocity(a, b, odd):
    """Signed reflection kernel in fluid, separate from circular wall.

    No wall response, including a held-out label, enters the wall mask.
    The stored velocity axes are not needed for differential constraints.
    """
    fluid = np.linalg.norm(a, axis=1) < .996
    u = a[fluid]
    result = np.zeros((len(SPECS), len(b), len(a)))
    if not len(u):
        return result
    mirror = u*[1., -1.]
    scale = np.array(list(product((.21, .30, .4, .50, .65), (.24, .34, .44), (.03, .12))))

    def kernel(p):
        d = p[None, :, None, :] / scale[:, None, None, :2]
        k = lambda r: np.exp(-.5*((d-r[None, None]/scale[:, None, None, :2])**2).sum(-1))
        return k(u) + (-1. if odd else 1.)*k(mirror)

    G = kernel(u) + np.eye(len(u))*scale[:, 2, None, None]
    W = np.linalg.solve(G, kernel(b).transpose(0, 2, 1)).transpose(0, 2, 1)
    if not odd:
        W += (1.-W.sum(2, keepdims=True))/len(u)
    W[:, np.linalg.norm(b, axis=1) >= .996] = 0.
    result[:, :, fluid] = W
    return result


def maps(a, b, mode=True):
    even = velocity(a, b, False)
    return np.stack([pressure(a, b, mode), velocity(a, b, True), even, even], axis=-1)


def folds(a, scheme):
    """Hold the innermost sites across every object together.

    The nested folds deliberately score inner sites more often. Each score
    is made without using any of the omitted sites, on any object.
    """
    if scheme == "point":
        for j in range(len(a)):
            yield np.array([j])
    elif scheme == "annulus":
        order = np.argsort(np.sum(a*a, axis=1), kind="stable")
        for frac in (.1, .2, .3):
            yield order[:max(1, round(frac*len(a)))]
    else:
        raise ValueError(scheme)


def calibration(a, scheme, mode):
    matrix = []
    ids = []
    for held in folds(a, scheme):
        keep = np.ones(len(a), bool)
        keep[held] = False
        tmp = np.zeros((len(SPECS), len(held), len(a), 4))
        tmp[:, :, keep] = maps(a[keep], a[held], mode)
        matrix.append(tmp)
        ids.extend(held)
    return np.concatenate(matrix, axis=1), np.array(ids)


def predict(s, z, scheme="annulus", mode=True):
    """Same driver predictions, 2 x 30 candidates and 320 steps as stretch."""
    if ("y" in z or z["sy"].size or "ay" in z or set(z) != {"x", "xm", "q", "sx", "sy", "w"}
            or not np.all(z["q"] == z["q"][0])):
        raise ValueError("unlabelled shared HX queries required")
    q, idx, values = driver_fit(s, z, trace=True)
    a = 2.*q.astype(float)-1.
    b = 2.*z["q"][0].astype(float)-1.
    if len(a) < 4 or s["y"].shape[2] != 4 or np.linalg.norm(a, axis=1).max() > 1.01:
        raise ValueError("invalid HX reference")
    n = len(idx)
    B, ids = calibration(a, scheme, mode)
    P = np.einsum("ftsc,dnsc->dfntc", B, values[:, :n])
    same = idx[:, :, None] == ids[None, None, :]
    i, k, j = np.nonzero(same)
    # Compact the observed rows without inventing observations on missing sites.
    pred = P[:, :, i, j, :].reshape(60, 1, 1, -1, 4)
    truth = s["y"][i, k].astype(float)[None]
    scale = s["y"].astype(float).std((0, 1)).clip(1.e-7)
    w = np.full((1, len(i)), 1./len(i))
    coeff = optimize(pred/scale, None, truth/scale, w, "stack", 320)
    A = maps(a, b, mode)
    operator = np.einsum("dfc,frsc->drsc", coeff.reshape(2, len(SPECS), 4), A)
    result = np.einsum("drsc,dnsc->nrc", operator, values[:, n:])
    gain = np.sqrt(np.sum(operator**2, axis=(0, 2)))
    return result, dict(pressure_weights=coeff.reshape(2, len(SPECS), 4)[:, :, 0].sum(0).tolist(),
                        pressure_gain_max=float(gain[:, 0].max()), sites=len(q), held=len(ids))
