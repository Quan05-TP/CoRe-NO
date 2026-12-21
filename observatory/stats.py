"""H10 paired inference for an [8, N] panel of trajectory RMSEs.

Each draw uses the same trajectory or whole-block multiset for every arm.
A crossed draw independently resamples the eight seed rows, keeping one
common seed multiset across all observations and arms. Repeating a fixed
control across the rows adds no observations. The best control is selected
anew after each reduction, including each seed-specific point estimate.

lo95 and hi95 bound the two-sided percentile interval for trajectory draws.
block_ retains all trajectories of each sampled physical condition, with
multiplicity, then divides by the resulting trajectory count. crossed_ adds
seed draws to these block draws. crossed_track_ is a separate sensitivity
check pairing seed and individual trajectory draws. Singleton blocks use
identical trajectory and block draws. All reported gains are percentages
of the comparator's mean RMSE, with positive values indicating improvement.

The one-sided lower tail at 0.025 implements the Bonferroni split of 0.05
across the two designated directional primary tests. This is numerically
the same lower limit as a two-sided 95% interval. The 0.05 one-sided limit
is also reported. Stability requires all eight seed wins, gain above the
earlier numerical tie threshold (1e-4 percent), and positive adjusted lower
limits in the trajectory, block, and crossed-block analyses. The intervals
are approximate. Reselecting nearly tied controls can be nonregular. The
comparison does not adjust for a post-hoc choice of primary method, metric,
layout or panel. Other comparisons and macro intervals are descriptive.
"""
from functools import lru_cache
from numbers import Integral

import numpy as np

PANELS = ("Acoustic", "Maze", "RB", "CFD")
# Both acoustic panels reuse the exact same trained weights.
FOLDS = (0, 0, 1, 2)
SCHEMES = ("", "block_", "crossed_", "crossed_track_")


def _check(primary, controls, blocks, draws, seed):
    if (not isinstance(draws, Integral) or isinstance(draws, bool) or draws < 2
            or not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0):
        raise ValueError("expected at least two draws and a nonnegative integer seed")
    if not isinstance(controls, dict) or not controls or any(
            not isinstance(k, str) or not k.strip() for k in controls):
        raise ValueError("expected a nonempty mapping from control names to RMSEs")
    if isinstance(blocks, (str,bytes)):
        raise ValueError("pass one string block identifier per trajectory")
    ids = tuple(blocks)
    if (any(not isinstance(b,str) or not b.strip() for b in ids)
            or len(set(ids)) < 2):
        raise ValueError("need at least two distinct nonempty block IDs")
    names = tuple(sorted(controls))
    values = np.stack([np.asarray(x, dtype=np.float64)
                       for x in (primary, *(controls[name] for name in names))])
    if (values.shape != (1+len(names),8,len(ids)) or
            not np.isfinite(values).all() or (values<0).any()):
        raise ValueError("expected aligned, finite nonnegative [8,N] trajectory RMSEs")
    return values,names,ids


@lru_cache(maxsize=8)
def _weights(ids, draws, seed, panel, fold):
    """Stable streams for common draws across arms and within-fold panel pairing."""
    n = len(ids)
    codes = {k:i for i,k in enumerate(dict.fromkeys(ids))}
    b = len(codes)

    def counts(size,stream,which):
        rng = np.random.default_rng([seed,stream,which])
        return rng.multinomial(size,np.full(size,1./size),size=draws).astype("f8")

    obs = counts(n,0,panel)/n
    weights = obs
    if b != n:
        weights = counts(b,1,panel)[:,[codes[k] for k in ids]]
        weights /= weights.sum(1,keepdims=True)
    seeds = counts(8,2,fold)/8
    for v in (obs,weights,seeds):
        v.setflags(write=False)
    return obs,weights,seeds


def _gain(matrix):
    best = matrix[:,1:].min(1)
    if np.any(best<=0):
        raise ValueError("relative gain is undefined for a zero-error best control")
    out = 100.*(1.-matrix[:,0]/best)
    if not np.isfinite(out).all():
        raise ValueError("non-finite gain")
    return out


def _panel(primary, controls, blocks, draws, seed, panel=0, fold=0):
    values,names,ids = _check(primary,controls,blocks,draws,seed)
    obs,grouped,seeds = _weights(ids,int(draws),int(seed),panel,fold)
    by_seed = values.mean(axis=2).T
    point = by_seed.mean(axis=0)
    winner = int(np.argmin(point[1:]))
    row = dict(control=names[winner], error=float(point[0]),
               control_error=float(point[winner+1]), gain_pct=float(_gain(point[None])[0]),
               seed_wins=int(np.count_nonzero(_gain(by_seed)>0)),
               n=len(ids), blocks=len(set(ids)), draws=int(draws))
    means = values.mean(axis=1).T
    flat = values.reshape(-1,len(ids)).T

    def crossed(weights):
        result = np.empty(int(draws))
        for lo in range(0,int(draws),1024):
            part = slice(lo,lo+1024)
            m = (weights[part] @ flat).reshape(-1,len(values),8)
            result[part] = _gain(np.einsum("bas,bs->ba",m,seeds[part]))
        return result

    trajectory = _gain(obs @ means)
    crossed_block = crossed(grouped)
    block = trajectory if grouped is obs else _gain(grouped @ means)
    crossed_track = crossed_block if grouped is obs else crossed(obs)
    return row,(trajectory,block,crossed_block,crossed_track)


def _intervals(samples):
    out = {}
    for name,v in zip(SCHEMES,samples):
        lo,one,hi = np.quantile(v,[.025,.05,.975])
        out[name+"lo95"] = float(lo)
        out[name+"hi95"] = float(hi)
        out[name+"lower_one_sided95"] = float(one)
    out["adjusted_lower"] = min(out[p+"lo95"] for p in SCHEMES[:3])
    out["one_sided_lower"] = min(out[p+"lower_one_sided95"] for p in SCHEMES[:3])
    return out


def contrast(primary, controls, blocks, draws=10000, seed=129):
    """Return a JSON-compatible flat comparison against the lowest-mean RMSE.

    Inputs must already be paired in the same seed and trajectory order.
    For ungrouped panels pass the N distinct trajectory identifiers as blocks.
    An exact tie for the point-estimate control is broken alphabetically.
    """
    out,samples = _panel(primary,controls,blocks,draws,seed)
    out.update(_intervals(samples))
    out["stable"] = (out["seed_wins"]==8 and out["gain_pct"]>1.e-4
                     and out["adjusted_lower"]>0.)
    return out


def macro(panels, draws=10000, seed=129):
    """Descriptive means of panel relative gains, for four panels and three families.

    Pass {task: (primary, controls, blocks)} with exactly the four PANELS keys.
    For every replicate, choose each panel's lowest mean control separately.
    The family summary averages the two acoustic gains before giving each
    physical family one third of the weight. The panel summary uses one
    quarter per panel. No physical-unit errors are pooled. Panels have
    independent trajectory/condition streams. The same seed indices are
    drawn in Acoustic and Maze, with separate seed streams for CFD and RB.
    Intervals condition on the chosen families and training data, without
    implying uncertainty over new equations or new source datasets.
    """
    if not isinstance(panels,dict) or set(panels)!=set(PANELS):
        raise ValueError("expected exactly Acoustic, Maze, RB, CFD")
    parts = [_panel(*panels[t],draws,seed,i,FOLDS[i]) for i,t in enumerate(PANELS)]
    gains = np.asarray([p["gain_pct"] for p,_ in parts])
    arrays = np.stack([a for _,a in parts])
    out = {}
    for key,w in (("family",[1/6,1/6,1/3,1/3]), ("panel",[.25]*4)):
        samples = np.einsum("p,psd->sd",w,arrays)
        out[key] = dict(gain_pct=float(gains @ w), n=sum(p["n"] for p,_ in parts),
                        panels=4, families=3, draws=int(draws), **_intervals(samples))
    return out
