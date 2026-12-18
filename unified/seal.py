"""Pin every forecast before enabling independent physical-unit scoring.

Keep the digest returned by commit outside the scoring folder. Pass that
digest to score after provisioning the withheld labels. No labels are
needed to commit. Score receipts use quadrature-weighted RMSE, averaging
over channels. Delta receipts compare signed differences, with groups
paired by offsets (0,4), (1,5), (2,6), (3,7) in each block of eight.
"""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import fields, panels
from .stats import _check, _digest, _encode, _finite, _unique


GRIDS = ("Grid22", "Grid24", "Step3", "Step4")
OUTPUTS = ("scores", "deltas", "numeric", "numeric_delta")


def _read(path):
    _check(path.is_file() and not path.is_symlink(), "missing or linked file " + path.name)
    return path.read_bytes()


def _save(path, data):
    raw = _encode(data)
    with path.open("xb") as stream:
        stream.write(raw)
    return _digest(raw)


def _pairs(count):
    _check(count > 0 and count % 8 == 0, "incomplete groups of eight")
    left = np.arange(count).reshape(-1, 8)[:, :4].ravel()
    return left, left + 4


def _inputs(cache, task):
    raw = _read(cache / f"{task}.test.npz")
    pin = _digest(raw)
    _check(pin == panels.panel(cache, task, "test"), "changed panel " + task)
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        _check(len(z.files) == len(set(z.files)) and
               set(z.files) <= {"q", "w", "group", "f", "prior_seconds", "context"} and
               {"q", "w", "group", "f"} <= set(z.files), "invalid forecast panel " + task)
        q, w, group, f = (z[k] for k in ("q", "w", "group", "f"))
        if "context" in z.files:
            panels.validate_context(dict(f=f, context=z["context"]))
    n = 1000 if task == panels.PUBLIC else panels.N["test"]
    _check(group.shape == (n,) and group.dtype.kind == "U" and len(set(group)) == n and
           all(s.strip() for s in group), "wrong count or duplicate groups " + task)
    _check(w.ndim == 2 and w.shape[0] == n and q.shape == (*w.shape, 2) and
           f.ndim == 4 and f.shape[:2] == w.shape and f.shape[2] >= 1 and f.shape[3] == 6
           and all(np.isfinite(a).all() for a in (q, w, f)) and (w >= 0).all()
           and np.allclose(w.sum(1), 1., atol=1.e-5), "invalid geometry " + task)
    i, j = _pairs(n)
    _check(np.array_equal(q[i], q[j]) and np.array_equal(w[i], w[j]),
           "paired query order or weights differ " + task)
    return pin, dict(group=group, q=q, w=w), f.shape[:-1]


def _forecast(path, identity, panel, shape):
    raw = _read(path)
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        _check(sorted(z.files) == ["meta", "pred"], "wrong archive fields " + path.name)
        pred, meta = z["pred"], z["meta"]
    _check(pred.dtype.kind == "f" and pred.shape == shape and np.isfinite(pred).all(),
           "invalid prediction " + path.name)
    _check(meta.shape == () and meta.dtype.kind in "SU", "wrong metadata " + path.name)
    row = json.loads(meta.item(), object_pairs_hook=_unique)
    _check((row["task"], row["arm"], row["seed"]) == identity and
           type(row["seed"]) is int and row["panel"] == panel, "wrong identity " + path.name)
    _check(all(_finite(row[k]) for k in ("seconds", "inference", "budget")) and
           row["budget"] > 0 and all(type(row[k]) is int and row[k] >= 0
                                    for k in ("steps", "params")), "invalid cost " + path.name)
    return _digest(raw), row, pred


def _verify(root, cache, tasks, arms, seeds):
    tasks, arms, seeds = list(tasks), list(arms), list(seeds)
    for axis in (tasks, arms, seeds):
        _check(axis and len(axis) == len(set(axis)), "empty or repeated axis")
    _check(set(tasks) <= {*fields.ALL, panels.PUBLIC}, "unsupported held-out system")
    _check(all(type(a) is str and a.replace("-", "").replace("_", "").isalnum()
               and a not in GRIDS for a in arms), "invalid method")
    _check(all(type(s) is int and s >= 0 for s in seeds), "invalid seed")
    forecast = root / "forecast"
    expected = {f"{t}.{a}.{s}.npz": (t, a, s) for t in tasks for a in arms for s in seeds}
    _check(not forecast.is_symlink() and set(expected) == {p.name for p in forecast.glob("*.npz")},
           "incomplete or unexpected forecast files")
    panels_by_task = {t: _inputs(cache, t) for t in tasks}
    pins, jobs, budgets = {}, {}, {}
    for name, identity in expected.items():
        t = identity[0]
        panel, _, shape = panels_by_task[t]
        pins[name], meta, pred = _forecast(forecast / name, identity, panel, shape)
        _check(budgets.setdefault(t, meta["budget"]) == meta["budget"], "budget mismatch " + t)
        jobs[identity] = meta, pred
    manifest = dict(version=1, tasks=tasks, arms=arms, seeds=seeds, data_seed=panels.SEED,
                    panels={t: p[0] for t, p in panels_by_task.items()}, forecasts=pins,
                    pair_offsets=[[i, i+4] for i in range(4)], metric="physical_weighted_rmse")
    return manifest, panels_by_task, jobs


def commit(root, cache, tasks, arms, seeds):
    """Return SHA-256 of the write-once seal. Identical retries are harmless."""
    root, cache = Path(root), Path(cache)
    manifest = _verify(root, cache, tasks, arms, seeds)[0]
    path = root / "seal.json"
    if path.exists():
        _check(_read(path) == _encode(manifest), "different forecast already sealed")
        return _digest(_encode(manifest))
    return _save(path, manifest)


def _receipts(pred, truth, inputs, meta, digest):
    y = truth["y"].astype("f8")
    _check(pred.shape == y.shape and np.isfinite(pred).all(), "invalid control prediction")
    p = pred.astype("f8")
    w = inputs["w"].astype("f8")
    w /= w.sum(1, keepdims=True)
    groups = inputs["group"].tolist()
    i, j = _pairs(len(groups))
    pairs = [json.dumps([groups[a], groups[b]], separators=(",", ":")) for a, b in zip(i, j)]
    for mode, ids, estimate, actual, weights in (
            ("field", groups, p, y, w),
            ("difference", pairs, p[j]-p[i], y[j]-y[i], w[i])):
        rmse = np.sqrt((np.square(estimate - actual).mean(2) * weights).sum(1))
        _check(np.isfinite(rmse).all(), "nonfinite error")
        yield dict(meta, groups=ids, errors=rmse.tolist(), median=float(np.median(rmse)),
                   distinct=_digest(estimate.astype("<f8", copy=False).tobytes()),
                   seal=digest, metric=mode + "_weighted_rmse")


def score(root, cache, digest):
    """Recheck all sealed bytes before loading a label. Publish only full scores."""
    root, cache = Path(root), Path(cache)
    raw = _read(root / "seal.json")
    _check(_digest(raw) == digest, "seal digest mismatch")
    seal = json.loads(raw, object_pairs_hook=_unique)
    tasks, arms, seeds = (seal[k] for k in ("tasks", "arms", "seeds"))
    manifest, inputs, jobs = _verify(root, cache, tasks, arms, seeds)
    _check(raw == _encode(manifest), "forecast or panel changed after commit")
    _check(not any((root / d).exists() or (root / d).is_symlink()
                   for d in (*OUTPUTS, "scored.json")), "score outputs already exist")
    from . import truth
    pins = {}
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for d in OUTPUTS:
            (stage / d).mkdir()
        for t in tasks:
            panel, public, shape = inputs[t]
            labels = truth.truth(t, panels.SEED, len(public["group"]))
            _check(all(np.array_equal(public[k], labels[k]) for k in public) and
                   labels["y"].shape == shape and np.isfinite(labels["y"]).all(),
                   "scoring and sealed panels disagree " + t)
            grids = () if t == panels.PUBLIC else GRIDS
            _check(set(labels["finer"]) == set(labels["seconds"]) == set(grids),
                   "unexpected numerical controls " + t)
            for s in seeds:
                for a in [*arms, *grids]:
                    if a in grids:
                        secs = labels["seconds"][a]
                        _check(_finite(secs) and secs > 0., "invalid solve timing")
                        pred = labels["finer"][a]
                        meta = dict(task=t, arm=a, seed=s, panel=panel, steps=0, params=0,
                                    seconds=0., inference=secs, budget=jobs[t, arms[0], s][0]["budget"],
                                    shared_across_seeds=True)
                        dirs = OUTPUTS[2:]
                    else:
                        meta, pred = jobs[t, a, s]
                        dirs = OUTPUTS[:2]
                    for d, row in zip(dirs, _receipts(pred, labels, public, meta, digest)):
                        key = f"{d}/{t}.{a}.{s}.json"
                        pins[key] = _save(stage / key, row)
        result = dict(seal=digest, receipts=pins)
        _save(stage / "scored.json", result)
        for d in (*OUTPUTS, "scored.json"):
            (stage / d).rename(root / d)
    return result
