"""Development-only ambiguity of exterior-to-center reconstruction.

python -B -m ident.ambiguity CACHE --out OUT

CACHE may be a panels root or one of its dense/sparse folders. Distances
are RMS across measured cells (outside) and across all withheld cells
(inside), in units of the training center anomaly scale. Multiply exterior distances by xscale and interior distances by scale
for physical units. The two scales differ on the cross-response probes.

For two possible fields i,j let d_x,d_y denote those distances. At any
exterior RMS noise budget eps >= d_x/2 the same measurement (x_i+x_j)/2
is admissible under either field. By the triangle inequality every rule
has max center RMSE >= d_y/2 on this observation. Predicting their center
midpoint attains this radius for this two-element problem. Taking a maximum
over pairs gives a lower bound for the finite candidate family. The mask
and confidence must stay fixed and no object identifier can be observed.
This is an adversarial bounded-noise claim, not a generalization bound,
a bound for Gaussian noise or a lower bound on ordinary mean clean RMSE.
Only exact exterior matches certify ambiguity at zero noise.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from . import panels, crossfield


EPS = (0., .01, .025, .05, .1, .2, .3, .5, .75, 1.)
QUANTILES = (.1, .5, .9, .95)


def _rms(a, b):
    # Direct subtraction preserves exact matches and very small differences.
    out = np.empty((len(a), len(b)))
    for start in range(0, len(a), 16):
        d = a[start:start+16, None] - b[None]
        out[start:start+len(d)] = np.sqrt(np.einsum("ijk,ijk->ij", d, d) / a.shape[1])
    return out


def _load(folder, task):
    values, pins, seen = [], {}, set()
    for split in ("train", "val"):
        path = folder / f"{task}.{split}.npz"
        if path.is_symlink():
            raise ValueError("panel links not accepted")
        z = panels.read(path)
        pins[path.name] = panels.digest(path)
        g = z["group"].astype(str)
        x, y = z["x"], z["y"]
        if (g.ndim != 1 or not len(g) or len(set(g)) != len(g)
                or seen.intersection(g) or not all(v.strip() for v in g)):
            raise ValueError("invalid or repeated group")
        seen.update(g)
        if (x.shape != (len(g), 3, panels.SIDE, panels.SIDE)
                or y.shape != (len(g), int(panels.CORE.sum()))
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("unexpected panel shape or nonfinite values")
        if split == "train":
            scale = float(z["scale"])
            if not (np.isfinite(scale) and scale > 0):
                raise ValueError("invalid scale")
            mask = x[0, 1].astype(bool)
            layout = "dense" if np.array_equal(mask, panels.sensor("dense")) else "sparse"
            if not np.array_equal(mask, panels.sensor(layout)):
                raise ValueError("unrecognized sensor layout")
        if not (x[:, 1:] == mask).all() or x[:, 0, ~mask].any():
            raise ValueError("different mask, confidence, or hidden data")
        years = np.arange(len(g))
        if task in panels.CLIMATE:
            if not all(re.fullmatch(task + r"-[0-9]{4}-(0[1-9]|1[0-2])", v) for v in g):
                raise ValueError("expected monthly group identifiers")
            years = np.array([int(v[-7:-3]) for v in g])
        values.append((x[:, 0, mask].astype(float), y.astype(float), g, years))
    return values, layout, scale, pins


def _draws(years, climate, seed, repeats):
    """Resample queries, conditional on the entire training reference library."""
    rng = np.random.default_rng(seed)
    for span in ((1, 2) if climate else (1,)):
        ids = (years - years.min()) // span
        blocks = [np.flatnonzero(ids == k) for k in np.unique(ids)]
        if len(blocks) < 2 or len({len(b) for b in blocks}) != 1:
            continue
        pick = rng.integers(len(blocks), size=(repeats, len(blocks)))
        name = f"{span}yr" if climate else "object"
        yield name, len(blocks), np.asarray(blocks)[pick].reshape(repeats, -1)


def _statistics(draws, metrics, base, epsilon=None):
    rows = []
    for name, v in metrics.items():
        freq = name == "coverage"
        fn = (lambda a: np.mean(a, axis=-1, keepdims=True).T) if freq else (
            lambda a: np.quantile(a, QUANTILES, axis=-1))
        est = fn(v)
        labels = ("mean",) if freq else tuple(f"q{int(p*100):02d}" for p in QUANTILES)
        current = [dict(base, epsilon=epsilon, metric=name, statistic=k, value=float(t))
                   for k, t in zip(labels, est)]
        for unit, n, index in draws:
            lo, hi = np.quantile(fn(v[index]), [.025, .975], axis=-1)
            for row, a, b in zip(current, lo, hi):
                row.update({f"{unit}_blocks": n, f"{unit}_lo": float(a), f"{unit}_hi": float(b)})
        rows.extend(current)
    return rows


def analyze(folder, task, repeats=2000, seed=7421, eps=EPS):
    if task not in (*panels.TASKS, *crossfield.TASKS) or repeats < 1 or not all(np.isfinite(e) and e >= 0 for e in eps):
        raise ValueError("invalid task, repetitions or noise radii")
    (train, val), layout, scale, pins = _load(Path(folder), task)
    climate = task in panels.CLIMATE
    xscale = scale
    if task in crossfield.TASKS:
        receipt = Path(folder).parent/(task+".source.json")
        info = json.loads(receipt.read_bytes())
        if info["task"] != task or info["y_scale"] != scale:
            raise ValueError("cross-response scales mismatch")
        for split in ("train","val"):
            if info["splits"][split]["panels"][layout] != pins[f"{task}.{split}.npz"]:
                raise ValueError("cross-response input mismatch")
        xscale = info["x_scales"][layout]
        pins[receipt.name] = panels.digest(receipt)
    base = dict(task=task, layout=layout, scale=scale, xscale=xscale)
    vx, vy, vg, years = val
    draws = list(_draws(years, climate, seed, repeats))
    stats, pairs, bounds = [], [], []
    for ref_split, (x, y, g, ref_years) in (("train", train), ("val", val)):
        dx, dy = _rms(vx, x), _rms(vy, y)
        ok = vg[:, None] != g[None, :]
        if climate:
            ok &= years[:, None] != ref_years[None, :]
        dx[~ok] = np.inf

        def pair(i, j, kind, e=None):
            return dict(base, kind=kind, epsilon=e, query=str(vg[i]), ref_split=ref_split,
                        reference=str(g[j]), exterior_rms=float(dx[i, j]),
                        center_rms=float(dy[i, j]), required_noise=float(dx[i, j]/2),
                        radius=float(dy[i, j]/2), physical_noise=float(xscale*dx[i, j]/2),
                        physical_radius=float(scale*dy[i, j]/2))

        ids = np.arange(len(vg))
        if ref_split == "train":
            if not ok.any(axis=1).all():
                raise ValueError("no eligible training reference")
            # Fix nearest neighbors without using hidden targets. Resolve ties
            # by cache row order and retain every query, including easy ones.
            nearest = dx.argmin(axis=1)
            pairs.extend(pair(i, j, "nearest") for i, j in enumerate(nearest))
            dist, diff = dx[ids, nearest], dy[ids, nearest]
            stats.extend(_statistics(draws, dict(exterior_rms=dist, center_rms=diff,
                                                required_noise=dist/2, radius=diff/2), base))
        for e in eps:
            # This maximization deliberately uses development labels. It is a
            # witness search, never used for fitting or selecting predictions.
            feasible = dx <= 2*e
            best = np.where(feasible, dy/2, -1.).argmax(axis=1)
            hit = feasible[ids, best]
            r = np.where(hit, dy[ids, best]/2, 0.)
            if ref_split == "train":
                pairs.extend(pair(i, best[i], "max_radius", e) for i in ids[hit])
                stats.extend(_statistics(draws, dict(coverage=hit.astype(float),
                                                     radius_zero_if_unmatched=r), base, e))
            record = dict(base, ref_split=ref_split, epsilon=e, physical_epsilon=xscale*e,
                          queries=len(vg), matched=int(hit.sum()), radius=0., physical_radius=0.,
                          admissible_pairs=int(feasible.sum())//(2 if ref_split == "val" else 1))
            if hit.any():
                i = int(np.where(hit, r, -1).argmax())
                record.update(pair(i, best[i], "global_witness", e))
            bounds.append(record)
    summary = dict(base, train=len(train[0]), val=len(vx), sensors=vx.shape[1],
                   distinct_neighbors=len({r["reference"] for r in pairs if r["kind"] == "nearest"}),
                   sha256=pins, resampling={k:n for k,n,_ in draws})
    return summary, pairs, stats, bounds


def run(cache, out, tasks=None, repeats=2000, seed=7421):
    root, out = Path(cache), Path(out)
    folders = [root/k for k in ("dense", "sparse") if (root/k).is_dir()] or [root]
    tables = {"pairs": [], "summary": [], "bounds": []}
    info = dict(protocol=__doc__, seed=seed, repeats=repeats, epsilon=EPS, quantiles=QUANTILES,
                code_sha256=panels.digest(Path(__file__)), numpy=np.__version__, panels=[],
                notes=[
                    "Each validation query is paired to a fixed training library by minimum exterior RMS only.",
                    "Monthly climate pairs always differ in year. Repeated training references are allowed.",
                    "95% percentile bootstrap intervals condition on that library. Non-climate units are objects.",
                    "Climate units are calendar years and consecutive two-year blocks. Few blocks and residual "
                    "dependence limit inference. Missing interval columns mean insufficient balanced blocks.",
                    "For each fixed epsilon, coverage is the share with an admissible training neighbor. "
                    "Radius quantiles count unmatched queries as zero. No CI is claimed for extreme witnesses.",
                    "Bounds tabulates maxima separately for validation-training and validation-validation pairs. "
                    "A zero with no admissible pairs is vacuous. These are development diagnostics only."])
    for folder in folders:
        requested = tasks or [t for t in panels.TASKS if (folder/f"{t}.train.npz").exists()]
        for task in requested:
            panel, pairs, stats, bounds = analyze(folder, task, repeats, seed)
            info["panels"].append(panel)
            for key, rows in zip(tables, (pairs, stats, bounds)):
                tables[key].extend(rows)
    if not info["panels"]:
        raise ValueError("no development panels")
    out.mkdir(exist_ok=True, parents=True)
    for key, rows in tables.items():
        path = out/(key+".csv")
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with path.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    info["csv_sha256"] = {k: panels.digest(out/(k+".csv")) for k in tables}
    (out/"ambiguity.json").write_text(json.dumps(dict(info, **tables), indent=2, allow_nan=False)
                                     + "\n", encoding="utf8")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", choices=(*panels.TASKS, *crossfield.TASKS))
    p.add_argument("--repeats", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7421)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
