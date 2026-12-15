"""Group-balanced validation of perturbations to a frozen field.

A conservative empirical criterion, not a confidence bound for unseen domains.
"""
from itertools import combinations

import numpy as np


def simplex(gram):
    """Active-set enumeration for a small positive definite expert Gram."""
    m = len(gram)
    if not 1 <= m <= 8 or not np.isfinite(gram).all():
        raise ValueError('invalid Gram')
    best, result = np.inf, None
    for size in range(1, m+1):
        for ii in combinations(range(m), size):
            ids = list(ii)
            w = np.linalg.solve(gram[np.ix_(ids, ids)], np.ones(size))
            w = w/w.sum()
            if w.min() < -1.e-9:
                continue
            a = np.zeros(m)
            a[ids] = w.clip(min=0)
            a /= a.sum()
            cost = a @ gram @ a
            if cost < best:
                best, result = cost, a
    return result


def aggregate(err, groups, stations=None):
    """Average cases per group, optionally equalizing stations inside lakes."""
    _, inverse = np.unique(groups, return_inverse=True)
    inverse = inverse.reshape(-1)
    if stations is not None:
        pair = np.stack([inverse, np.unique(stations, return_inverse=True)[1].reshape(-1)], 1)
        key, idx = np.unique(pair, return_inverse=True, axis=0)
        return aggregate(aggregate(err, idx), key[:, 0])
    result = np.zeros((int(inverse.max())+1,)+err.shape[1:])
    np.add.at(result, inverse, err)
    return result / np.bincount(inverse).reshape((-1,)+(1,)*(err.ndim-1))


def calibrate(per_group, blind):
    """Estimate background and response shrinkage per channel.

    The first blind experts never read target response values. When there
    are no response rows, the second-stage increment is exactly zero.
    """
    n, nc, m, _ = per_group.shape
    if not 1 <= blind <= m or n < 2:
        raise ValueError('empty validation or background')
    out = []
    for g in per_group.transpose(1, 0, 2, 3):
        scale = np.maximum(np.diagonal(g.mean(0)), 1.e-14)
        gram = g.mean(0) + .001*np.diag(scale)
        base = np.zeros(m)
        base[:blind] = simplex(gram[:blind, :blind])
        free = simplex(gram)
        delta = free-base
        # Reduction in squared error at step t is 2*t*b - t*t*c.
        b = -np.einsum('i,bij,j->b', base, g, delta)
        c = np.einsum('i,bij,j->b', delta, g, delta).clip(min=0)
        mean_energy = c.mean()
        denom = mean_energy + .005 * (base @ gram @ base) + 1.e-14
        gain = b.mean() - 1.64*b.std(ddof=1)/np.sqrt(n)
        # Do not accept a direction with poor alignment across case groups.
        step = np.clip(gain/denom, 0., 1.) if blind < m else 0.
        out.append(dict(blind=base.tolist(), raw=free.tolist(), step=float(step),
                        b=float(b.mean()), conservative_b=float(gain), energy=float(mean_energy),
                        risk=(base+step*delta).tolist(), groups=n))
    return out
