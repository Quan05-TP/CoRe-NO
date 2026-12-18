"""Paired percent RMSE gains on H6, H7 and the external families.

Every bootstrap replicate re-selects the best control. Repeated predictions of
a deterministic arm preserve pairing and never increase the trajectory count.
The four-endpoint Bonferroni bound applies to two metrics on two new systems.
"""
from functools import lru_cache
from hashlib import sha256

import numpy as np

from chronos.report import BOOT, _blocks, _counts


def _conditions(task, ids):
    if task in ("CFD", "RB", "Acoustic"):
        return _blocks(task, ids)
    if task not in ("Gray", "Active", "Shear"):
        raise ValueError("unknown task " + str(task))
    names = []
    for group in ids:
        if "-" not in group or not all(group.rsplit("-", 1)):
            raise ValueError("missing condition or trajectory index")
        names.append(group.rsplit("-", 1)[0])
    return np.unique(names, return_inverse=True)[1].ravel()


@lru_cache(maxsize=2)
def _weights(task, ids, draws):
    # All arms and endpoints with this row order use the same bootstrap draws.
    block = _conditions(task, ids)
    nb = int(block.max()) + 1
    if nb < 2:
        raise ValueError("need at least two independent conditions")
    rng = np.random.default_rng([BOOT, int(sha256(task.encode()).hexdigest()[:8], 16)])
    obs = _counts(len(ids), draws, rng)
    seed = _counts(8, draws, np.random.default_rng(BOOT))
    blocked = obs
    if task in ("RB", "Gray", "Active", "Shear"):
        # Resampling a physical condition retains all of its trajectories.
        # Renormalize by sampled count to retain trajectory-weighted means.
        blocked = _counts(nb, draws, rng)[:, block]
        blocked /= blocked.sum(1, keepdims=True)
    for weights in (obs, seed, blocked):
        weights.setflags(write=False)
    return obs, seed, blocked, nb


def _gain(sample, task):
    best = sample[:, 1:].min(1)
    if np.any(best <= 0):
        raise ValueError(f"{task}: undefined gain against a zero-error control")
    return 100.*(1.-sample[:, 0]/best)


def compare(task, ids, errors, primary, refs, draws=10000):
    """Return per-task paired gains, all confidence limits in percentage points."""
    ids = tuple(map(str, ids))
    refs = tuple(map(str, refs))
    if len(ids) < 2 or len(set(ids)) != len(ids) or not all(g.strip() for g in ids):
        raise ValueError("need distinct nonempty trajectory IDs")
    if not refs or len(set(refs)) != len(refs) or primary in refs:
        raise ValueError("need distinct controls excluding primary")
    if not isinstance(draws, int) or draws < 100:
        raise ValueError("need at least 100 draws")
    names = (primary, *refs)
    if any(a not in errors for a in names):
        raise ValueError("missing an eligible arm")
    values = np.stack([np.asarray(errors[a], dtype=float) for a in names])
    if (values.shape != (len(names), 8, len(ids)) or not np.isfinite(values).all()
            or (values < 0).any()):
        raise ValueError("expected finite nonnegative [8,n] trajectory RMSEs")
    obs, seeds, block, nb = _weights(task, ids, draws)
    by_seed = values.mean(2).T
    point = by_seed.mean(0)
    best = int(point[1:].argmin())+1
    wins = int((_gain(by_seed, task) > 0).sum())
    ans = dict(error=float(point[0]), control_error=float(point[best]), control=names[best],
               gain_pct=float(_gain(point[None], task)[0]), seed_wins=wins, n=len(ids), blocks=nb)

    means = values.mean(1).T
    trajectory = _gain(obs @ means, task)
    grouped = trajectory if block is obs else _gain(block @ means, task)
    # Cross independent seed and trajectory draws. Each draw uses one seed
    # vector for the whole panel. Chunk the matrix product to bound memory.
    flat = values.reshape(-1, len(ids)).T
    crossed = np.empty(draws)
    for lo in range(0, draws, 1024):
        part = slice(lo, lo+1024)
        v = (obs[part] @ flat).reshape(-1, len(names), 8)
        crossed[part] = _gain(np.einsum("bas,bs->ba", v, seeds[part]), task)
    lower = []
    for key, sample in (("", trajectory), ("block_", grouped), ("crossed_", crossed)):
        adjusted, low, high = np.quantile(sample, [.0125, .025, .975])
        lower.append(float(adjusted))
        ans[key+"lo95"], ans[key+"hi95"] = float(low), float(high)
    ans["adjusted_lower"] = min(lower)
    ans["stable"] = wins == 8 and min(ans[k+"lo95"] for k in ("", "block_", "crossed_")) > 0
    return ans
