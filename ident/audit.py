"""Forecast-only commit followed by independent physical-unit scoring.

Keep the returned SHA-256 outside the experiment folder. Only score() takes
a label directory. The ordinary estimand is mean per-object RMSE over the
100 center sites. Delta RMSE compares signed field changes across disjoint
pairs. For Earth panels, adjacent years are paired by calendar month.
"""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


EARTH = ("AIR", "MSLP", "SST")
YEARS = tuple(range(2015, 2025))
OUTPUTS = ("scores", "deltas", "raw")
SIDE = 20
M = 100


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def _unique(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), "duplicate JSON keys")
    return obj


def _read(path):
    _check(path.is_file() and not path.is_symlink(), "missing or linked file " + path.name)
    return path.read_bytes()


def _npz(path, fields):
    raw = _read(path)
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        _check(sorted(z.files) == sorted(fields), "unexpected fields in " + path.name)
        return _sha(raw), dict(z)


def _json(path, value):
    raw = _encode(value)
    with path.open("xb") as f:
        f.write(raw)
    return _sha(raw)


def _float(x, shape):
    return x.shape == shape and x.dtype.kind == "f" and np.isfinite(x).all()


def _groups(group, name):
    _check(group.ndim == 1 and len(group) and group.dtype.kind == "U" and
           len(set(group)) == len(group) and all(s.strip() for s in group),
           "invalid or repeated groups in " + name)
    return group.tolist()


def _panel(cache, task):
    seen, pins = set(), {}
    splits=("test",) if (cache/"EXTERIOR_ONLY").is_file() else ("train", "val", "test")
    for split in splits:
        name = f"{task}.{split}.npz"
        fields = ["x", "group"]
        if split != "test":
            fields += ["y"]
        if split == "train":
            fields += ["mean", "scale"]
        pins[name], p = _npz(cache / name, fields)
        g = _groups(p["group"], name)
        _check(seen.isdisjoint(g), "overlapping splits for " + task)
        seen.update(g)
        x = p["x"]
        _check(_float(x, (len(g), 3, SIDE, SIDE)), "invalid signal shape or values " + name)
        mask = x[:, 1]
        _check(((mask == 0) | (mask == 1)).all() and (mask.sum((1, 2)) > 0).all() and
               not mask[:, SIDE//4:3*SIDE//4, SIDE//4:3*SIDE//4].any() and
               not x[:, 0][mask == 0].any() and not x[:, 2][mask == 0].any(),
               "invalid mask or nonzero hidden input " + name)
        if split != "test":
            _check(_float(p["y"], (len(g), M)), "invalid development targets " + name)
        if split == "train":
            _check(_float(p["mean"], (SIDE, SIDE)) and _float(p["scale"], ()) and
                   p["scale"] > 0, "invalid training normalization " + name)
    _check(len(g) >= 2, "need at least one pair " + task)
    if task in EARTH:
        expected = [f"{task}-{year}-{month:02d}" for year in YEARS for month in range(1, 13)]
        _check(g == expected, "incorrect monthly holdout order " + task)
    return pins, g


def _forecast(path, key, panel, n, steps):
    pin, packet = _npz(path, ("meta", "pred"))
    meta, pred = packet["meta"], packet["pred"]
    _check(_float(pred, (n, M)), "invalid prediction " + path.name)
    _check(meta.shape == () and meta.dtype.kind in "US", "invalid metadata " + path.name)
    r = json.loads(meta.item(), object_pairs_hook=_unique)
    required = {"task", "arm", "seed", "panel", "steps", "params", "seconds", "inference", "budget"}
    _check(isinstance(r, dict) and required <= r.keys() and
           (r["task"], r["arm"], r["seed"]) == key and type(r["seed"]) is int and
           r["panel"] == panel, "mismatched receipt " + path.name)
    _check(type(r["steps"]) is int and r["steps"] in (0, steps)
           and type(r["params"]) is int and r["params"] >= 0 and
           all(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] >= 0.
               for k in ("inference", "seconds", "budget")) and
           r["budget"] > 0 and r["seconds"] <= r["budget"],
           "unmatched steps or invalid cost " + path.name)
    _encode(r)
    return pin, (r, pred)


def _verify(root, cache, tasks, arms, seeds, steps):
    tasks, arms, seeds = list(tasks), list(arms), list(seeds)
    _check(all(type(x) is str and x.replace("_", "").replace("-", "").isalnum()
               for x in tasks+arms), "invalid task or method")
    _check(all(type(s) is int and s >= 0 for s in seeds) and type(steps) is int and steps > 0,
           "invalid steps or seeds")
    for axis in (tasks, arms, seeds):
        _check(axis and len(set(axis)) == len(axis), "empty or repeated axis")
    forecast = root / "forecast"
    expected = {f"{t}.{a}.{s}.npz": (t, a, s) for t in tasks for a in arms for s in seeds}
    _check(not forecast.is_symlink() and {p.name for p in forecast.glob("*.npz")} == set(expected),
           "incomplete or foreign forecast set")
    pins, groups, panels = {}, {}, {}
    for task in tasks:
        batch, groups[task] = _panel(cache, task)
        pins.update(batch)
        panels[task] = batch[f"{task}.test.npz"]
    forecasts, jobs, budgets, matched = {}, {}, {}, {}
    for name, key in expected.items():
        task, arm, _ = key
        forecasts[name], jobs[key] = _forecast(forecast / name, key, panels[task],
                                               len(groups[task]), steps)
        meta = jobs[key][0]
        _check(budgets.setdefault(task, meta["budget"]) == meta["budget"],
               "different budgets for " + task)
        _check(matched.setdefault(arm, meta["steps"]) == meta["steps"],
               "inconsistent analytical and trained steps " + arm)
    stamp = dict(version=1, tasks=tasks, arms=arms, seeds=seeds, steps=steps,
                 budgets=budgets, panels=panels, cache=pins, forecasts=forecasts,
                 metric="mean per-object center RMSE in physical units",
                 pairing="disjoint consecutive objects, unmatched final object excluded from deltas",
                 earth="calendar year means, consecutive two-year blocks paired by month",
                 groups={t: dict(count=len(g), sha256=_sha(_encode(g))) for t, g in groups.items()})
    return stamp, groups, jobs


def commit(root, cache, tasks, arms, seeds, steps=2048):
    """Write one immutable receipt for a full panel and Cartesian forecast set."""
    root, cache = Path(root), Path(cache)
    manifest = _verify(root, cache, tasks, arms, seeds, steps)[0]
    path = root / "seal.json"
    if path.exists():
        _check(_read(path) == _encode(manifest), "different forecasts already sealed")
        return _sha(_encode(manifest))
    return _json(path, manifest)


def _pairing(task, groups):
    n = len(groups)
    if task in EARTH:
        left = np.arange(n).reshape(-1, 24)[:, :12].ravel()
        right = left+12
        units = [str(y) for y in YEARS]
        pairs = [f"{y}-{y+1}" for y in YEARS[::2]]
        return left, right, units, pairs, 12
    left = np.arange(0, n-1, 2)
    right = left+1
    pairs = [json.dumps([groups[i], groups[j]], separators=(",", ":")) for i,j in zip(left,right)]
    return left, right, groups, pairs, 1


def _rmse(pred, target):
    values = np.sqrt(np.square(pred-target).mean(1))
    _check(np.isfinite(values).all(), "nonfinite object RMSE")
    return values


def _evaluate(stage, task, groups, labels, manifest, jobs, digest, pins):
    pin, packet = _npz(labels / f"{task}.npz", ("y", "group"))
    _check(_groups(packet["group"], task) == groups, "label group order mismatch " + task)
    y = packet["y"]
    _check(y.dtype == np.dtype("float32") and _float(y, (len(groups), M)),
           "invalid scoring target " + task)
    y = y.astype("f8")
    i, j, units, pairs, block = _pairing(task, groups)
    dy = y[j]-y[i]
    for arm in manifest["arms"]:
        for seed in manifest["seeds"]:
            meta, prediction = jobs[task, arm, seed]
            pred = prediction.astype("f8")
            delta = pred[j]-pred[i]
            error, change = _rmse(pred, y), _rmse(delta, dy)
            name = f"{task}.{arm}.{seed}"
            key = "raw/"+name+".npz"
            np.savez(stage / key, errors=error, delta=change, group=np.asarray(groups))
            pins[key] = _sha(_read(stage / key))
            for folder, values, estimate, ids in (
                    ("scores", error, pred, units), ("deltas", change, delta, pairs)):
                key = f"{folder}/{name}.json"
                row = dict(meta, seal=digest, groups=ids, metric=folder,
                           errors=values.reshape(-1, block).mean(1).tolist(),
                           distinct=_sha(estimate.astype("<f8", copy=False).tobytes()))
                pins[key] = _json(stage / key, row)
    return dict(sha256=pin, objects=len(groups), pairs=len(i), score_groups=len(units),
                delta_groups=len(pairs), group_size=block, unmatched=len(groups)-2*len(i))


def score(root, cache, labels, digest):
    """Revalidate every input and forecast before opening any scoring target."""
    root, cache, labels = Path(root), Path(cache), Path(labels)
    raw = _read(root / "seal.json")
    _check(_sha(raw) == digest, "untrusted seal digest")
    sealed = json.loads(raw, object_pairs_hook=_unique)
    manifest, groups, jobs = _verify(root, cache, sealed["tasks"], sealed["arms"],
                                     sealed["seeds"], sealed["steps"])
    _check(raw == _encode(manifest), "inputs or predictions changed after commit")
    outputs = (*OUTPUTS, "scored.json")
    _check(not any((root / p).exists() or (root / p).is_symlink() for p in outputs),
           "fresh score directory required")
    pins, info = {}, {}
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for name in OUTPUTS:
            (stage / name).mkdir()
        for task in manifest["tasks"]:
            info[task] = _evaluate(stage, task, groups[task], labels, manifest, jobs, digest, pins)
        _check(len(pins) == 3*len(jobs), "incomplete score set")
        result = dict(seal=digest, forecasts=len(jobs), labels=info, receipts=pins,
                      code_sha256=_sha(Path(__file__).read_bytes()), numpy=np.__version__)
        _json(stage / "scored.json", result)
        for name in outputs:
            (stage / name).rename(root / name)
    return result
