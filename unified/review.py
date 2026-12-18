"""Audit and compare frozen score receipts, without forecasts or labels.

    python -B -m unified.review ROOT [--primary Shared] [--draws 10000]

The four reports contain separate simultaneous comparison families. Regime
and median tables are descriptive. Pooled fits have the same training time
in each task receipt, so task-level times should not be added together.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import fields, stats
from .seal import GRIDS, OUTPUTS, _pairs, _read
from .stats import _check, _digest, _encode, _unique


def _load(root, stage):
    raw = _read(root / "seal.json")
    digest = _digest(raw)
    manifest = json.loads(raw, object_pairs_hook=_unique)
    stamp = _read(root / "scored.json")
    scored = json.loads(stamp, object_pairs_hook=_unique)
    _check(scored["seal"] == digest, "seal digest mismatch")
    tasks, arms, seeds = (manifest[k] for k in ("tasks", "arms", "seeds"))
    synth = [t for t in tasks if t in fields.ALL]
    _check(set(tasks) <= {*fields.ALL, "SC"}, "unexpected system")
    _check(all(isinstance(a, str) and a.replace("-", "").replace("_", "").isalnum()
               and a not in GRIDS for a in arms), "invalid method")
    _check(all(type(s) is int and s >= 0 for s in seeds), "invalid seeds")
    expected = {}
    for d in OUTPUTS:
        numeric = d in OUTPUTS[2:]
        for t in synth if numeric else tasks:
            for a in GRIDS if numeric else arms:
                for s in seeds:
                    expected[f"{d}/{t}.{a}.{s}.json"] = (d, t, a, s)
    found = {f"{d}/{p.name}" for d in OUTPUTS for p in (root / d).glob("*.json")}
    _check(found == set(scored["receipts"]) == set(expected), "incomplete or foreign receipts")
    specs = [("abs", tasks, arms), ("delta", tasks, arms)]
    if synth:
        specs += [("full", synth, arms + list(GRIDS)), ("full_delta", synth, arms + list(GRIDS))]
    for name, _, _ in specs:
        (stage / name).mkdir()
    seen, costs, groups, budgets = {}, {}, {}, {}
    for key, (d, t, a, s) in expected.items():
        raw = _read(root / key)
        _check(_digest(raw) == scored["receipts"][key], "modified receipt " + key)
        row = json.loads(raw, object_pairs_hook=_unique)
        delta = d in ("deltas", "numeric_delta")
        metric = ("difference" if delta else "field") + "_weighted_rmse"
        _check(row["metric"] == metric and row["seal"] == digest and
               row["panel"] == manifest["panels"][t], "wrong seal or metric " + key)
        _check(budgets.setdefault(t, row["budget"]) == row["budget"],
               "unequal declared budgets " + key)
        cost = [row[k] for k in ("steps", "params", "seconds", "inference")]
        _check(costs.setdefault((t, a, s), cost) == cost, "field and delta costs differ " + key)
        _check(groups.setdefault((t, delta), row["groups"]) == row["groups"],
               "inconsistent group order " + key)
        if a in GRIDS:
            signature = (row["distinct"], row["errors"], cost)
            _check(row["shared_across_seeds"] and
                   seen.setdefault((t, a, delta), signature) == signature,
                   "inconsistent numerical control " + key)
        for name, systems, methods in specs:
            if (name.endswith("delta") == delta and t in systems and a in methods):
                (stage / name / Path(key).name).write_bytes(raw)
    for t in tasks:
        g = groups[t, False]
        i, j = _pairs(len(g))
        _check([json.loads(x) for x in groups[t, True]] ==
               [[g[l], g[r]] for l, r in zip(i, j)], "incorrect pair sequence " + t)
    return specs, seeds, dict(seal=digest, scored=_digest(stamp))


def _objects(data, tasks, arms, seeds, primary, mode):
    for task in tasks:
        x = {a: np.stack([data[task, a, s]["errors"] for s in seeds]) for a in arms}
        indices = np.arange(x[primary].shape[1])
        strata = [("all", indices)]
        if task in fields.ALL:
            strata += [(label, indices[k::4]) for k, label in enumerate(fields.REGIMES)]
        for regime, ids in strata:
            values = {a: arr[:, ids].mean(0) for a, arr in x.items()}
            left = values[primary]
            best = min((a for a in arms if a != primary), key=lambda a: (values[a].mean(), a))
            for a in arms:
                right = values[a]
                yield dict(metric=mode, task=task, regime=regime, primary=primary, arm=a,
                           objects=len(ids), seeds=len(seeds), mean=float(right.mean()),
                           median_object=float(np.median(right)),
                           median_all_seed_objects=float(np.median(x[a][:, ids])),
                           best_control=best, ratio=stats._ratio(left.mean(), right.mean()),
                           primary_wins=int((left < right).sum()), ties=int((left == right).sum()),
                           primary_win_rate=float((left < right).mean()))


def _costs(data, tasks, arms, seeds):
    for task in tasks:
        for arm in arms:
            records = [data[task, arm, s] for s in seeds]
            runs = records[:1] if arm in GRIDS else records
            train = np.array([r["seconds"] for r in runs])
            inference = np.array([r["inference"] for r in runs])
            budget = runs[0]["budget"]
            n = len(runs[0]["groups"])
            yield dict(task=task, arm=arm, reported_seeds=len(records), timed_runs=len(runs),
                       objects=n, budget=budget, steps=np.mean([r["steps"] for r in runs]),
                       params=np.mean([r["params"] for r in runs]), train_mean_s=train.mean(),
                       train_max_s=train.max(), over_budget=int((train > budget).sum()),
                       inference_mean_s=inference.mean(), per_object_ms=1.e3*inference.mean()/n,
                       mean_total_s=(train+inference).mean(),
                       distinct_predictions=len({r["distinct"] for r in records}))


def _csv(path, rows):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def review(root, primary="Shared", draws=10000, out=None):
    root = Path(root)
    out = Path(out) if out is not None else root / "report"
    _check(not out.exists(), "fresh report folder required")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        dest = stage / "report"
        dest.mkdir()
        specs, seeds, audit = _load(root, stage)
        rows, costs = [], []
        for name, tasks, arms in specs:
            stats.report(stage / name, dest / name, tasks, arms, seeds, primary=primary, draws=draws)
            data = stats._read(stage / name, tasks, arms, seeds)[0]
            # Synthetic tasks appear in both tables. Keep one row per arm.
            keep = [t for t in tasks if t == "SC"] if name in ("abs", "delta") else tasks
            mode = "delta" if name.endswith("delta") else "abs"
            rows.extend(_objects(data, keep, arms, seeds, primary, mode))
            if mode == "abs":
                costs.extend(_costs(data, keep, arms, seeds))
        summary = [r for r in rows if r["regime"] == "all"]
        regimes = [r for r in rows if r["regime"] != "all"]
        _csv(dest / "summary.csv", summary)
        if regimes:
            _csv(dest / "regime.csv", regimes)
        _csv(dest / "time.csv", costs)
        keys = ("metric", "task", "primary", "arm", "objects", "primary_wins", "ties", "primary_win_rate")
        _csv(dest / "object_wins.csv", [{k: r[k] for k in keys} for r in summary if r["arm"] != primary])
        notes = [
            "Each report is a separate simultaneous inference family.",
            "The full reports add Grid22, Grid24, Step3 and Step4 for simulations only.",
            "Strata follow index modulo four for both fields and paired differences.",
            "The SC benchmark has no synthetic strata.",
            "Summary medians are computed over seed-averaged objects and separately over all seed-object values.",
            "Wins compare seed-averaged object losses. Ties count toward the denominator.",
            "Pooled training costs repeat across tasks. Never add these times across tasks.",
            "Each grid control was timed once. Shared data generation costs are excluded.",
        ]
        audit.update(primary=primary, draws=draws, notes=notes,
                     output_sha256={p.relative_to(dest).as_posix(): _digest(p.read_bytes())
                                    for p in sorted(dest.rglob("*")) if p.is_file()})
        (dest / "audit.json").write_bytes(_encode(audit))
        dest.rename(out)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--primary", default="Shared")
    cli.add_argument("--draws", default=10000, type=int)
    cli.add_argument("--out", type=Path)
    print(review(**vars(cli.parse_args())))
