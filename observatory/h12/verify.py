"""Check H12's public tables and replay paired estimates from per-object RMSE.

Run python -m observatory.h12.verify PATH [--pin ORIGINAL_SHA256] on CPU.
Use the independently recorded seal digest to bind this replay to the run.
The archive does not contain target fields, weights or raw predictions.
Only the private scorer can rederive the RMSEs from those source files.
"""
import argparse
import csv
from itertools import product
import json
import math
import os
from pathlib import Path
import re

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from observatory.inputs import FOLDS, TASKS, fold, sha
from . import infer, model, policy, prepare, score, seal, train


COUNTS = dict(errors=2080, compute=240, inference=640, diagnostics=40,
              bands=240, observations=24, contrasts=384, macro=192, leave_condition=5,
              acquisition=1280)
SEEDS = range(8)
NAMES = set(prepare.CPU) | {"gain.NoTransport", "gain.NoAbstain", "gain.Positive"} | {
    f"{a}.{k}" for a in model.ARMS for k in ("Selected", "Updated", "Guard")}


def require(condition, where):
    if not condition:
        raise ValueError(f"H12 mismatch at {where}")


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-11)


def archive(root, pin):
    audit = json.loads((root / "audit.json").read_bytes())
    files = audit["files"]
    required = {"selection.json", "seal.json", "center.npz"} | {
        name + ".csv" for name in COUNTS}
    require(set(files) == required and audit["counts"] == COUNTS, "inventory")
    for name in required:
        require(sha(root / name) == files[name], name)
    require(audit["pin"] == files["seal.json"], "seal")
    if pin is not None:
        require(audit["pin"] == pin, "external pin")
    frozen = json.loads((root / "seal.json").read_bytes())
    pins = frozen["files"]
    require(len(pins) == 564 and all(re.fullmatch("[0-9a-f]{64}", h)
                                    for h in pins.values()), "seal inventory")
    for key, value in seal.PINS.items():
        require(pins[key] == value, key)
    require(files["selection.json"] == pins["selection.json"] and
            audit["labels"] == seal.LABELS, "manifests")
    require(audit["stats"] == sha(seal.stats.__file__) ==
            frozen["dependencies"]["observatory.stats"], "statistics")
    require(frozen["code"] == {k: sha(Path(__file__).with_name(k))
                               for k in seal.CODE}, "scoring and model code")
    tables = {}
    for name, count in COUNTS.items():
        with (root / (name + ".csv")).open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        require(len(rows) == count and all(None not in r and None not in r.values()
                                           for r in rows), name)
        tables[name] = rows
    return pins, tables, json.loads((root / "selection.json").read_bytes())


def budgets(tables, pins):
    jobs = set(product(FOLDS, model.ARMS, SEEDS))
    selected = {}
    for r in tables["compute"]:
        t, a, s = r["fold"], r["arm"], int(r["seed"])
        jobs.remove((t, a, s))
        steps, clock, fixed = (int(r[k]) for k in ("steps", "clock_step", "steps_step"))
        seconds, wall, discarded, prior, best, early = (
            float(r[k]) for k in ("seconds", "wall", "discarded", "prior", "best", "best512"))
        require(all(map(math.isfinite, (seconds, wall, discarded, prior, best, early)))
                and 0 < seconds <= train.CAP == 12 and wall > 0 and discarded >= 0
                and steps >= 512 and steps % train.BLOCK == 0
                and fixed in (0,) + train.STEPS and 0 <= clock <= steps
                and clock % train.BLOCK == 0 and best <= early
                and (best < prior) == bool(clock) and (early < prior) == bool(fixed)
                and pins[f"fits/{t}.{a}.{s}.pt"] == r["sha"], (t, a, s))
        selected[t, a, s, "clock"] = bool(clock)
        selected[t, a, s, "steps"] = bool(fixed)
    require(not jobs, "fits")
    jobs = set(product(TASKS, model.ARMS, SEEDS, infer.BUDGETS))
    for r in tables["inference"]:
        b, a = r["method"].split(".")
        t, s = r["task"], int(r["seed"])
        jobs.remove((t, a, s, b))
        require(int(r["observations"]) == len(prepare.ARMS) * seal.N[t] and
                0 < float(r["seconds"]) < math.inf and
                int(r["selected"]) == selected[fold(t), a, s, b], (t, a, s, b))
    require(not jobs, "inference")
    return selected


def acquisitions(rows, idx):
    ids = {(t, p, i) for t, n in seal.N.items() for p in prepare.ARMS for i in range(n)}
    fixed = {}
    for r in rows:
        t, p, i = r["task"], r["policy"], int(r["idx"])
        ids.remove((t, p, i))
        k = int(r["layout"])
        require(0 <= k < len(policy.NAMES) and all(
            r[f] == idx[t][f][i] for f in ("group", "block", "partition")), (t, p, i))
        if p == "Fixed":
            require(fixed.setdefault(fold(t), k) == k, "fixed layout")
        if p == "Geometry":
            require(k == 0, "geometry")
    require(not ids, "acquisition")


def centers(root, tables, selected):
    data = {k: {} for k in product(infer.BUDGETS, prepare.ARMS, TASKS)}
    keys = {".".join((*k, a)) for k in data for a in NAMES}
    with np.load(root / "center.npz", allow_pickle=False) as z:
        require(len(z.files) == len(keys) and set(z.files) == keys, "center keys")
        for row in tables["errors"]:
            b, p, t, a = (row[k] for k in ("budget", "policy", "task", "name"))
            key = ".".join((b, p, t, a))
            keys.remove(key)
            v = z[key]
            require(v.shape == (8, seal.N[t]) and v.dtype.kind == "f" and
                    np.isfinite(v).all() and (v >= 0).all() and
                    close(v.mean(), row["center"]), key)
            data[b, p, t][a] = v
    require(not keys, "missing center errors")
    for (b, p, t), panel in data.items():
        for a in prepare.CPU:
            v = panel[a]
            require((v == v[0]).all() and np.array_equal(v, data["clock", p, t][a]),
                    ("analytic", b, p, t, a))
        prior = panel["SpectralProbe"]
        for a in model.ARMS:
            used = [selected[fold(t), a, s, b] for s in SEEDS]
            choice = np.where(np.asarray(used)[:, None], panel[a + ".Updated"], prior)
            guard = panel[a + ".Guard"]
            require(np.array_equal(choice, panel[a + ".Selected"]) and
                    ((guard == choice) | (guard == prior)).all(), ("fallback", b, p, t, a))
    for row in tables["observations"]:
        require(int(row["readings"]) == (50 if row["policy"] == "Pilot" else 75),
                ("information", row["policy"]))
    return data


def tied(field, row, a, b, data, groups):
    if field == "best":
        keep = np.asarray(groups["RB"]) != row["omitted"]
        panel = data["clock", "Active", "RB"]
        return a in score.BASE and b in score.BASE and np.array_equal(
            panel[a][:, keep], panel[b][:, keep])
    if field != "control":
        return False
    key, task, label = row["budget"], row["task"], row["against"]
    if label == "other policies":
        return a in prepare.ARMS[1:] and b in prepare.ARMS[1:] and np.array_equal(
            data[key, a, task][row["name"]], data[key, b, task][row["name"]])
    choices = {"strong": score.BASE, "neural": [m + ".Guard" for m in score.MATCH]}
    panel = data[key, row["policy"], task]
    return a in choices.get(label, ()) and b in choices[label] and np.array_equal(panel[a], panel[b])


def verify(root, pin=None):
    root = Path(root)
    pins, tables, idx = archive(root, pin)
    acquisitions(tables["acquisition"], idx)
    data = centers(root, tables, budgets(tables, pins))
    groups = {t: idx[t]["block"] for t in TASKS}
    replay = score.compare(data, groups, draws=10000)
    for name, rows in zip(("contrasts", "macro", "leave_condition"), replay):
        require(len(rows) == COUNTS[name], name)
        for i, (actual, expected) in enumerate(zip(tables[name], rows)):
            require(actual.keys() == expected.keys(), name)
            for key, target in expected.items():
                got = actual[key]
                ok = (close(got, target) if isinstance(target, (float, np.floating))
                      else got == str(target) or tied(key, expected, got, target, data, groups))
                require(ok, (name, i, key, got, target))
    return {"seal": sha(root / "seal.json"), "checked_rows": COUNTS, "draws": 10000}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--pin", help="independently recorded SHA-256 of seal.json")
    args = parser.parse_args()
    print(json.dumps(verify(args.path, args.pin), sort_keys=True))
