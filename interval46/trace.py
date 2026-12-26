"""Identical H15 Trace on three complete frames, with a shifted query contrast.

The reference retains the old 25-to-50 pilot extrapolation, laws and
shrinkage. Only the measurement layout and target times change.
"""
from functools import lru_cache
import numpy as np
from . import trace_bank as bank
from .geometry import points

_CENTER = np.arange(100).reshape(10, 10)[3:7, 3:7].ravel()
_PATCH = np.indices((10, 10)).reshape(2, -1).T + 5
_DEST = np.column_stack((np.tile(_PATCH, (2, 1)), np.repeat([1, 2], 100)))


def _sites(name):
    obs=np.array([(x,y,t)for t in (-2,-1,0)for x,y in points(name)])
    order=np.lexsort((obs[:,1],obs[:,0],obs[:,2]))
    return order,tuple(map(tuple,obs[order]))


@lru_cache(maxsize=19)
def _prepare(sites,stable=True,lag=2):
    obs = np.asarray(sites)
    n = len(sites)
    cut = np.count_nonzero(obs[:, 2] < -1)
    left, right = np.nonzero((obs[:, 2, None] + 1 == obs[:, 2])
                             & (obs[:, :2, None] == obs[:, :2].T).all(1))
    if len(left) < 8 or len(set(sites)) != n or not 0 < cut < n:
        raise ValueError("incomplete pilot history")
    assert lag in (0,1,2)
    dest=_DEST.copy()
    dest[:,2]+=lag-2
    delta = obs[:, None] - np.vstack((obs, dest))
    pairs, index = np.unique(delta.reshape(-1, 3), axis=0, return_inverse=True)
    matrices = []
    for idx,(values, noise, _) in enumerate(bank._laws(pairs.T.astype(float))):
        if stable and 18<=idx<26:
            # The old 20-angle sum applied to radius*distance is not a
            # positive-definite radial kernel for arbitrary sites. Use the
            # exact circular integral J0 to retain the identical prior.
            from scipy.special import j0
            r=np.linspace(.08,5.,40)
            exp=(.9,1.45)[(idx-18)%2]
            speed=(.14,.16,.18,.20)[(idx-18)//2]
            w=r/(.22+r*r)**exp*np.exp(-.11*r*r)
            f=speed*pairs[:,2,None]*r
            values=(j0(np.hypot(pairs[:,0,None],pairs[:,1,None])*r)*
                    np.cos(f)*np.exp(-.05*f*f))@(w/w.sum())
        v = values[index].reshape(n, n + 200)
        gram = v[:, :n] + noise*np.eye(n)
        cross = v[:, n:]
        # Only the difference of the two gains enters the signed response.
        gain, precision, det = bank._condition(gram, cross)
        probe = bank._condition(gram[:cut, :cut], gram[:cut, cut:])[0]
        matrices.append((gain[:, 100:] - gain[:, :100], precision, det, probe))
    return (*(np.stack(a) for a in zip(*matrices)), cut, left, right)


def predict(z, name,stable=True,lag=2):
    ids, sites = _sites(name)
    z = np.asarray(z)
    if z.ndim != 2 or z.shape[1] != 75:
        raise ValueError("expected [N,75] observations")
    x = z[:, ids].astype(float)
    if not np.isfinite(x).all():
        raise ValueError("invalid scalar history")
    if len(x) == 0:
        return np.empty((0, 16))
    x -= x.mean(1, keepdims=True)
    gain, precision, det, probe, cut, left, right = _prepare(sites,stable,lag)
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
