"""Exploratory two-stage measurement policy for archived exteriors.

Frames 1-3 supply 45 ring readings. Tempered restricted likelihood weights
the 44 pre-existing laws. Each law uses a diffuse intercept, a common
unknown scale, and the law-aware kriging variance ratio relative to staying
on the ring. Choose the least weighted mean ratio for field and change.
One site can move once before frames 4-5. No relocation cost or delay.
The conditional risk is a proxy, not a guarantee for the Trace mixture.
"""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from evolve import panel
from latent import bank
from . import placement as p


@lru_cache(None)
def _laws():
    lookup = np.mgrid[-19:20, -19:20, -6:7].reshape(3, -1).astype(float)
    return tuple(bank._laws(lookup))


def plan():
    obs = p._coords(p.OLD, range(-4, 1))
    add = p._coords(p.NEW, [-1, 0])
    dst = p._coords(p.PATCH, [1, 2])
    oo, od = p._index(obs, obs), p._index(obs, dst)
    ao, ad = p._index(add, obs), p._index(add, dst)
    aa = p._index(add[:2], add[:2])
    ratios = []
    for values, noise, _ in _laws():
        rho = values[aa[1, 0]]
        k = values[oo] + noise*np.eye(75)
        c, cross, target = values[od], values[ao], values[ad]
        site = values[aa] + noise*np.eye(2)
        base = p._base(k, c, noise, rho)[1]
        scores = [base]
        for i in range(15):
            keep = np.delete(np.arange(75), [5*i+3, 5*i+4])
            a, b = k[np.ix_(keep, keep)], c[keep]
            gain, old = p._base(a, b, noise, rho)
            cr = cross[:, keep]
            m = bank._condition(a, cr.T)[0].T.reshape(-1, 2, len(keep))
            residual = site + m @ (m@a - 2*cr.reshape(m.shape)).transpose(0, 2, 1)
            residual = .5*(residual + residual.transpose(0, 2, 1))
            cov = (target-cr@gain+(a@gain-b).mean(0)).reshape(-1, 2, 200)
            coeff = np.linalg.inv(residual) @ cov
            field = (coeff*cov).sum(1).mean(1)
            change = ((coeff[:, :, 1::2]-coeff[:, :, ::2]) *
                      (cov[:, :, 1::2]-cov[:, :, ::2])).sum(1).mean(1)
            scores.append(old-np.column_stack((field, change)))
        ratios.append(np.vstack(scores)/base)
    out = np.stack(ratios)
    if out.shape != (44, 4276, 2) or not np.isfinite(out).all() or out.min() <= 0:
        raise ArithmeticError("invalid conditional risks")
    return out


def sites(idx):
    if not 0 <= idx <= 4275:
        raise ValueError("unknown policy")
    layout = np.tile(p.OLD, (5, 1, 1))
    if idx:
        i, j = divmod(idx-1, len(p.NEW))
        layout[3:, i] = p.NEW[j]
    return layout


def _obs(idx):
    return np.column_stack((sites(idx).reshape(75, 2), np.repeat(np.arange(-4, 1), 15)))


@lru_cache(None)
def _prefix():
    first = _obs(0)[:45]
    indices = p._index(first, first)
    maps = [bank._condition(v[indices]+noise*np.eye(45), np.zeros((45, 1)))
            for v, noise, _ in _laws()]
    return np.stack([r[1] for r in maps]), np.array([r[2] for r in maps])


def _weights(z, precision, det, penalty=0.):
    df = z.shape[1]-1
    e = np.einsum("lij,ij->il", z@precision, z)/df
    logits = -.19*(det+df*np.log(e.clip(1.e-15))) - penalty
    w = np.exp(logits-logits.max(1, keepdims=True))
    return w/w.sum(1, keepdims=True)


def choose(first, ratios):
    if first.shape[1:] != (3, 15) or not np.isfinite(first).all():
        raise ValueError("expected only three observed frames")
    z = first.reshape(len(first), 45).astype(float)
    z -= z.mean(1, keepdims=True)
    z /= np.sqrt(np.mean(z*z, axis=1, keepdims=True)).clip(1.e-12)
    return (_weights(z, *_prefix()) @ ratios.mean(2)).argmin(1)


@lru_cache(12)
def _maps(idx):
    obs = _obs(idx)
    dst = np.column_stack((np.tile(p.PATCH, (2, 1)), np.repeat([1, 2], 100)))
    oo, od = p._index(obs, obs), p._index(obs, dst)
    out = []
    for law, noise, _ in _laws():
        k = law[oo]+noise*np.eye(75)
        gain, prec, det = bank._condition(k, law[od])
        probe = bank._condition(k[:45, :45], k[:45, 45:])[0]
        out.append((gain, prec, det, probe))
    return tuple(np.stack(t) for t in zip(*out))


def forecast(x, idx):
    """Trace forecast with the true space-time coordinates of the 75 readings."""
    xy = sites(idx)
    z = x[:, np.arange(5)[:, None], xy[:, :, 0], xy[:, :, 1]].astype(float)
    mu = z[:, -1:].mean(2, keepdims=True)
    scale = np.sqrt(((z-mu)**2).mean((1, 2), keepdims=True)).clip(1.e-8)
    z = ((z-mu)/scale).astype("f4").astype(float).reshape(len(z), 75)
    shift = z.mean(1, keepdims=True)
    z -= shift
    m, prec, det, probe = _maps(idx)
    residual = (z[:, :45]@probe - z[:, 45:]).transpose(1, 0, 2)
    penalty = 3*np.log(np.mean(residual**2, 2)+.02*np.mean(z*z, 1, keepdims=True)+1.e-15)
    w = _weights(z, prec, det, penalty)
    raw = (z@m).transpose(1, 0, 2).reshape(len(z), 44, 2, 100)
    mean = np.einsum("il,ilkj->ikj", w, raw)
    delta = raw[:, :, 1]-raw[:, :, 0]
    d = mean[:, 1]-mean[:, 0]
    spread = np.einsum("il,ilj->ij", w, (delta-d[:, None])**2)
    signal = np.mean(d*d, 1, keepdims=True)
    alpha = signal/(signal+.42*np.mean(spread, 1, keepdims=True)+1.e-15)
    # One cross-site transition is not a temporal difference.
    same = (xy[1:] == xy[:-1]).all(2)
    diff = np.diff(z.reshape(len(z), 5, 15), axis=1)
    contrast = np.mean(diff[:, same]**2, axis=1)
    fast = np.clip((contrast/(np.mean(z*z, 1)+1.e-15)-.5)/.65, 0., 1.)[:, None]
    alpha *= .52+.48*fast
    avg = mean.mean(1)
    mean -= (.18*(1.-fast)*(avg-avg.mean(1, keepdims=True)))[:, None]
    mean[:, 0] += .5*(1.-alpha)*d
    mean[:, 1] -= .5*(1.-alpha)*d
    return ((mean+shift[:, :, None])*scale+mu).astype("f4").astype(float)


def forecasts(x, ratios):
    static = int(ratios.mean((0, 2)).argmin())
    decisions = choose(x[:, :3, panel.MASK], ratios)
    pred = dict(ring=forecast(x, 0), static=forecast(x, static))
    if not np.allclose(pred["ring"], p.predict(x, panel.MASK), rtol=1.e-6, atol=1.e-7):
        raise ValueError("no-move Trace mismatch")
    adaptive = np.empty_like(pred["ring"])
    for idx in np.unique(decisions):
        rows = decisions == idx
        adaptive[rows] = forecast(x[rows], int(idx))
    pred["adaptive"] = adaptive
    return pred, decisions


def replay(work, ratios):
    """Score each system separately and resample whole RB parameter blocks."""
    from chronos.report import _blocks
    source = Path(bank.__file__).parent / "results"
    results, choices = [], {}
    for h, sub in zip(("H3", "H4", "H5"), ("latent_raw", "latent_fourth", "latent_fifth")):
        hashes = json.loads((source/h/"seal.json").read_bytes())["sources"]
        for task in panel.TASKS:
            path = work / sub / (task+".test.npz")
            if panel.sha(path) != hashes[path.name]:
                raise ValueError("archive mismatch")
            with np.load(path, allow_pickle=False) as z:
                predictions, action = forecasts(z["x"], ratios)
                choices[h+"_"+task] = action.tolist()
                ids, y = z["group"].tolist(), z["y"].astype(float)
            groups = _blocks(task, ids)
            n = len(np.unique(groups))
            draws = np.random.default_rng(8314).multinomial(n, np.full(n, 1/n), 10000)[:, groups]
            for endpoint in ("errors", "change"):
                errors = {}
                for name, pred in predictions.items():
                    residual = pred-y
                    if endpoint == "change":
                        residual = np.diff(residual, axis=1)
                    errors[name] = np.sqrt((residual**2).mean((1, 2)))
                for name, control in (("adaptive", "ring"), ("adaptive", "static"), ("static", "ring")):
                    new, old = errors[name], errors[control]
                    lo, hi = np.quantile(100*(1-(draws@new)/(draws@old)), [.025, .975])
                    results.append(dict(panel=h, task=task, metric=endpoint, policy=name,
                                        control=control, trajectories=len(ids), blocks=n,
                                        rmse=new.mean(), reference=old.mean(),
                                        gain_pct=100*(1-new.mean()/old.mean()), lo95=lo, hi95=hi))
    return results, choices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    ratios = plan()
    static = int(ratios.mean((0, 2)).argmin())
    rows, actions = replay(args.work, ratios)
    used = {int(idx) for seq in actions.values() for idx in seq} | {static}
    moves = {}
    for idx in sorted(used - {0}):
        i, j = divmod(idx-1, len(p.NEW))
        moves[idx] = dict(removed=p.OLD[i].tolist(), added=p.NEW[j].tolist())
    report = dict(laws=44, static=static, swaps=4275, observations=[45, 30],
                  criterion="prefix-weighted mean field and change kriging variance ratio",
                  fixed="unweighted mean over all 44 laws and both endpoints",
                  moves=moves, decisions_in_archive_order=actions)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "policy.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    with (args.out / "policy.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
