"""Scalar Trace for the irregular observation plans in H14.

The scalar branch uses all 50 or 75 acquired primary-field readings and
their integer time coordinates. It never treats a velocity component as a
scalar. The last two pilot times are held out together for the internal
forecast check, including any additional scalar samples at either time.
Temporal contrast uses only same-site pairs separated by one time step.
Disagreement shrinkage is computed on the full hidden square before
returning the central 4x4, as in latent.bank. No response labels enter.
"""
from functools import lru_cache

import numpy as np

from latent import bank
from . import menu


_CENTER = np.arange(100).reshape(10, 10)[3:7, 3:7].ravel()
_PATCH = np.indices((10, 10)).reshape(2, -1).T + 5
_DEST = np.column_stack((np.tile(_PATCH, (2, 1)), np.repeat([1, 2], 100)))


def _sites(k):
    if (not isinstance(k, (int, np.integer)) or isinstance(k, bool)
            or not 0 <= k < len(menu.PLANS)):
        raise ValueError("expected a single H14 plan index")
    plan = menu.PLANS[k]
    ids = np.flatnonzero(plan[:, 1] == 0)
    # Match the order used by a dense boolean mask for each time.
    obs = plan[ids][:, [2, 3, 0]].copy()
    obs[:, 2] -= int(menu.FIRST[:, 0].max())
    order = np.lexsort((obs[:, 1], obs[:, 0], obs[:, 2]))
    return ids[order], tuple(map(tuple, obs[order]))


@lru_cache(maxsize=19)
def _prepare(sites):
    """Cache six short, twelve extended and one common pilot-only operator."""
    obs = np.asarray(sites)
    n = len(sites)
    cut = np.count_nonzero(obs[:, 2] < -1)
    left, right = np.nonzero((obs[:, 2, None] + 1 == obs[:, 2])
                             & (obs[:, :2, None] == obs[:, :2].T).all(1))
    if len(left) < 40 or len(set(sites)) != n or not 0 < cut < n:
        raise ValueError("incomplete pilot history")
    delta = obs[:, None] - np.vstack((obs, _DEST))
    pairs, index = np.unique(delta.reshape(-1, 3), axis=0, return_inverse=True)
    matrices = []
    for values, noise, _ in bank._laws(pairs.T.astype(float)):
        v = values[index].reshape(n, n + 200)
        gram = v[:, :n] + noise*np.eye(n)
        cross = v[:, n:]
        # Only the difference of the two gains enters the signed response.
        gain, precision, det = bank._condition(gram, cross)
        probe = bank._condition(gram[:cut, :cut], gram[:cut, cut:])[0]
        matrices.append((gain[:, 100:] - gain[:, :100], precision, det, probe))
    return (*(np.stack(a) for a in zip(*matrices)), cut, left, right)


def predict(z, k):
    """Map normalized menu.PLANS[k] readings [N,75] to center changes [N,16]."""
    ids, sites = _sites(k)
    z = np.asarray(z)
    if z.ndim != 2 or z.shape[1] != 75:
        raise ValueError("expected [N,75] observations")
    x = z[:, ids].astype(float)
    if not np.isfinite(x).all():
        raise ValueError("invalid scalar history")
    if len(x) == 0:
        return np.empty((0, 16))
    x -= x.mean(1, keepdims=True)
    gain, precision, det, probe, cut, left, right = _prepare(sites)
    df = x.shape[1] - 1
    energy = np.einsum("lij,ij->il", x @ precision, x) / df
    evidence = -.5 * (det + df*np.log(energy.clip(1.e-15)))
    risk = ((x[:, :cut] @ probe - x[:, cut:]) ** 2).mean(2).T
    level = np.mean(x*x, 1, keepdims=True)
    logits = .38*evidence - 3.*np.log(risk + .02*level + 1.e-15)
    weights = np.exp(logits - logits.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    change = (x @ gain).transpose(1, 0, 2)
    mean = np.einsum("il,ilj->ij", weights, change)
    spread = np.einsum("il,ilj->ij", weights, (change - mean[:, None])**2)
    signal = np.mean(mean**2, 1, keepdims=True)
    alpha = signal / (signal + .42*spread.mean(1, keepdims=True) + 1.e-15)
    contrast = np.mean((x[:, right] - x[:, left])**2, 1, keepdims=True)
    fast = np.clip((contrast/(level + 1.e-15) - .50)/.65, 0., 1.)
    return mean[:, _CENTER] * (alpha * (.52 + .48*fast))
