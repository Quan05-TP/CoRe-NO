"""Development-only, post hoc audit of approximate input/output collisions.

This module has no training entry point. It deliberately sees the targets of
both train objects. Nonzero registration errors can mimic a field difference,
and even an exact match in this representation does not establish physical
nonuniqueness. No named example is an independent statistical replicate.
"""
import os

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .data import _split


PROTOCOLS = {
    "strict": dict(radius=.025, coverage=.5, near=.25, quantile=.9, far=1.),
    "sparse": dict(radius=.025, coverage=0., near=.25, quantile=.9, far=1.),
    "exploratory": dict(radius=.075, coverage=0., near=.5, quantile=.75, far=1.),
}


def identity(task, i):
    return hashlib.sha256(f"{task}/train/{i}".encode()).hexdigest()[:16]


def candidates(features, g, e, keep, rng, k=4, sample=4096):
    """Directed external nearest neighbours union uniform unordered controls."""
    ids = np.flatnonzero(keep)
    group = g[ids]
    # Equal missing entity codes are not evidence of shared identity.
    codes = {v: i for i, v in enumerate(e) if v is not None}
    entity = np.array([codes.get(v, -1-i) for i, v in enumerate(e)])[ids]
    x = features[ids]
    pairs, total = set(), 0
    # Random keys over eligible upper triangle, then retain the smallest.
    reservoir = np.empty((0, 3))
    for a in range(0, len(ids), 64):
        b = min(a+64, len(ids))
        ok = (group[a:b, None] != group) & (entity[a:b, None] != entity)
        d = cdist(x[a:b], x, "sqeuclidean")
        d[~ok] = np.inf
        for i, row in enumerate(d, a):
            for j in row.argsort(kind="stable")[:k]:
                if np.isfinite(row[j]):
                    pairs.add(tuple(sorted((int(ids[i]), int(ids[j])))))
        i, j = np.nonzero(np.triu(ok, k=a+1))
        total += len(i)
        entries = np.column_stack((rng.random(len(i)), ids[i+a], ids[j]))
        reservoir = np.vstack((reservoir, entries))
        if len(reservoir) > sample:
            reservoir = reservoir[reservoir[:, 0].argpartition(sample)[:sample]]
    controls = {(int(i), int(j)) for _, i, j in reservoir}
    return pairs, controls, total


def _standard(x):
    x = np.asarray(x, dtype=float)
    sd = x.std(axis=0)
    live = sd > 1.e-7
    if not live.any():
        return np.zeros((len(x), 1))
    return ((x[:, live]-x[:, live].mean(0))/sd[live])/np.sqrt(live.sum())


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=float))))


class Cloud:
    """Bidirectionally register every external point, without subsampling."""
    def __init__(self, a):
        self.xy = a[:, :, :2]
        sd = a.std((0, 1), dtype=np.float64)
        self.active = np.where(sd > 1.e-7)[0]
        self.sd = sd[self.active]
        self.values = a[:, :, self.active]
        self.trees = [cKDTree(x) for x in self.xy]

    def distance(self, i, j):
        err, radius, mean = [], [], []
        for a, b in ((i, j), (j, i)):
            d, pos = self.trees[b].query(self.xy[a], workers=1)
            err.append(_rms((self.values[a]-self.values[b, pos])/self.sd))
            radius.append(float(d.max()))
            mean.append(float(d.mean()))
        return max(err), max(radius), max(mean)

    def screen(self):
        # A compact signature for shortlisting only. Distances in the report
        # are always recomputed on both *full* clouds, never this projection.
        nodes = self.xy[0, np.linspace(0, self.xy.shape[1]-1, 64, dtype=int)]
        projected = np.stack([x[t.query(nodes)[1]] for x, t in zip(self.values, self.trees)])
        return _standard(projected.reshape(len(projected), -1))


def drivers(d, sites):
    x = d["x"]
    if not d["xm"].all():
        raise ValueError("variable external lengths require explicit registration")
    aligned = np.all(x[:, :, :2] == x[:1, :, :2])
    raw = None if aligned else Cloud(x)
    features = _standard(x.reshape(len(x), -1)) if aligned else raw.screen()
    x_dims = features.shape[1]
    panel = None
    if sites:
        k = d["sx"].shape[1]
        if sites != 16 or k % sites or not k:
            raise ValueError("expected a 16-station panel")
        panel = Cloud(np.concatenate((d["sx"][:, ::k//sites], d["sy"][:, ::k//sites]), axis=2))
        features = np.hstack((features, panel.screen()))

    def evaluate(i, j):
        ext, dx, mx = (raw.distance(i, j) if raw is not None else
                       (float(np.linalg.norm(features[i, :x_dims]-features[j, :x_dims])), 0., 0.))
        obs, ds, ms = panel.distance(i, j) if panel else (0., 0., 0.)
        return dict(driver=max(ext, obs), external=ext, sensors=obs,
                    x_max=dx, x_mean=mx, sx_max=ds, sx_mean=ms)

    return features, evaluate, ("aligned" if aligned else "bidirectional")


def register(a, b):
    """One-to-one mutual nearest neighbours on a single side of the cut."""
    if np.array_equal(a, b) and len(np.unique(a, axis=0)) == len(a):
        both = np.arange(len(a))
        return both, both, np.zeros(len(a))
    dist = cdist(a, b)
    col = dist.argmin(1)
    row = np.flatnonzero(dist.argmin(0)[col] == np.arange(len(a)))
    return row, col[row], dist[row, col[row]]


def side(q, y, i, j, indices, scale, prefix, minimum):
    a, b = indices[i], indices[j]
    rows, cols, distance = register(q[i, a], q[j, b])
    delta = y[i, a[rows]]-y[j, b[cols]]
    result = {}
    for name, policy in PROTOCOLS.items():
        ok = distance <= policy["radius"]
        n = int(ok.sum())
        coverage = n/max(len(a), len(b))
        valid = n >= minimum and coverage >= policy["coverage"]
        values = dict(left=len(a), right=len(b), common=n, coverage=coverage,
                      max=float(distance[ok].max()) if n else None,
                      mean=float(distance[ok].mean()) if n else None,
                      rmse=_rms(delta[ok]/scale) if n else None, valid=valid)
        for c in range(len(scale)):
            values[f"rmse_raw_{c}"] = _rms(delta[ok, c]) if n else None
        result[name] = {prefix+"_"+k: v for k, v in values.items()}
    return result


def distribution(rows, field):
    v = [r[field] for r in rows if r[field] is not None]
    if not v:
        return dict(n=0)
    q = np.quantile(v, [0, .01, .1, .5, .75, .9, .99, 1])
    return dict(n=len(v), **dict(zip("min p01 p10 p50 p75 p90 p99 max".split(), q.tolist())))


def summarize(rows, name):
    policy = PROTOCOLS[name]
    controls = [r["hidden_rmse"] for r in rows if r["random"] and r["registered"]]
    threshold = (max(policy["far"], float(np.quantile(controls, policy["quantile"])))
                 if len(controls) >= 30 else None)
    for r in rows:
        r["close"] = (r["registered"] and max(r["driver"], r["visible_rmse"]) <= policy["near"])
        r["hit"] = bool(r["close"] and threshold is not None and r["hidden_rmse"] >= threshold)
    result = dict(policy=policy, hidden_threshold=threshold, calibration_n=len(controls))
    for kind in ("random", "nearest", "union"):
        pool = [r for r in rows if kind == "union" or r[kind]]
        valid = [r for r in pool if r["registered"]]
        close = [r for r in valid if r["close"]]
        fields = ("driver", "x_max", "sx_max", "visible_common", "hidden_common",
                  "visible_coverage", "hidden_coverage")
        result[kind] = dict(n=len(pool), registered=len(valid), close=len(close),
                            near_driver=sum(r["driver"] <= policy["near"] for r in valid),
                            close_hidden_ge_one_sd=sum(r["hidden_rmse"] >= 1.0 for r in close),
                            hits=sum(r["hit"] for r in close) if threshold is not None else None,
                            unfiltered={key: distribution(pool, key) for key in fields},
                            registered_dist={key: distribution(valid, key) for key in
                                             ("driver", "visible_rmse", "hidden_rmse")},
                            close_hidden=distribution(close, "hidden_rmse"))
    result["largest_hidden_among_close"] = sorted(
        (r for r in rows if r["close"]), key=lambda r: -r["hidden_rmse"])[:5]
    return result


def audit(task, d, g, e, sites, out, seed):
    q, y, present = d["q"], d["y"], d["w"] > 0
    visible = [np.flatnonzero(v) for v in (q[:, :, 1] < .5) & present]
    hidden = [np.flatnonzero(v) for v in (q[:, :, 1] >= .5) & present]
    keep = np.array([len(a)*len(b) > 0 for a, b in zip(visible, hidden)])
    scale = np.maximum(y[present].std(0, dtype=float), 1.e-7)
    signature, evaluate, method = drivers(d, sites)
    near, random, total = candidates(signature, g, e, keep, np.random.default_rng(seed))
    ids = [identity(task, i) for i in range(len(g))]
    minimum = 1 if task == "Lake" else 2
    report = dict(task=task, sites=sites, n=len(g), groups=len(set(g)),
                  entities=len(set(e)-{None}), usable=int(keep.sum()), eligible_pairs=total,
                  queries=[int(present.sum(1).min()), int(present.sum(1).max())],
                  x_points=d["x"].shape[1], driver_method=method, y_sd=scale.tolist(),
                  minimum_points_per_side=minimum, seed=seed)
    tables = {name: [] for name in PROTOCOLS}
    for i, j in sorted(near | random):
        base = dict(a=ids[i], b=ids[j], nearest=(i, j) in near, random=(i, j) in random,
                    **evaluate(i, j))
        v = side(q, y, i, j, visible, scale, "visible", minimum)
        h = side(q, y, i, j, hidden, scale, "hidden", minimum)
        for name, policy in PROTOCOLS.items():
            registered = (v[name]["visible_valid"] and h[name]["hidden_valid"] and
                          max(base["x_max"], base["sx_max"]) <= policy["radius"])
            tables[name].append(dict(**base, **v[name], **h[name], registered=registered))
    for name, rows in tables.items():
        report[name] = summarize(rows, name)
        path = out / f"{task}_{sites}_{name}.csv.gz"
        with gzip.open(path, "wt", newline="", compresslevel=3) as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        stats = report[name]["union"]
        print(task, sites, name, "pairs/registered/close/hits",
              *(stats[k] for k in ("n", "registered", "close", "hits")),
              "threshold", report[name]["hidden_threshold"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--po-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=129)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    report = dict(
        split="train only, sorted NPZ files. ID = sha256(task/train/zero-based-index)[:16].",
        domain="Visible y-coordinate <0.5, hidden >=0.5 in normalized coordinates (depth for Lake).",
        selection="Different groups and entities. Union of 4-nearest external signatures per object "
                  "and 4096 uniform unordered controls without replacement. Pools may overlap. "
                  "Not an exhaustive search. No field response used for screening.",
        drivers="Aligned arrays use per-site standardization over objects and RMS over active "
                "dimensions. Otherwise retain all points, standardize raw channels including "
                "coordinates across training points, take worse directional nearest-neighbor RMS. "
                "Unaligned shortlist uses 64 first-object anchors. AR16 includes every second "
                "station and takes worse of drivers and station RMS. AR0 ignores stations.",
        metric="Equal point/channel RMS in train SD. Raw per-channel RMSE in CSV. Mutual nearest "
               "matches on each side separately, both sides must meet count and coverage, and "
               "both external clouds must have Hausdorff distance <= radius. Coverage is lesser "
               "of both fractions. Close requires driver and visible RMS <= near. Hit additionally "
               "requires hidden RMS >= max(far, quantile among registered controls). Null hits "
               "means <30 registered controls. Strict is primary. Sparse relaxes only "
               "coverage. Exploratory relaxes geometry and thresholds. Spatial mismatch "
               "and sparse coverage limit interpretation.",
        systems={})
    for task in ("AR", "PO", "Lake", "HX", "LDC"):
        d, g, e = _split((args.po_root if task == "PO" else args.root) / task, "train")
        for sites in ([0, 16] if task == "AR" else [0]):
            report["systems"][f"{task}_{sites}"] = audit(task, d, g, e, sites, args.out, args.seed)
            (args.out/"summary.json").write_text(
                json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        del d


if __name__ == "__main__":
    main()
