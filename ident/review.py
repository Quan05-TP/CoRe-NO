"""Synchronized year-block review of accepted ident score receipts.

    python -m ident.review ROOT --primary Resolve --draws 10000

Requires seal.json, scored.json and scores/, deltas/, raw/. Never opens
predictions, cached inputs or withheld labels. All relative errors are
ratios of means. The two retrospective minima reselect controls by task in
each replicate. All fixed controls share one simultaneous family per metric.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from unified import stats
from . import audit
from .audit import _check, _encode, _sha, _unique


EXTERNAL = ("Mean", "Harmonic", "Ridge", "KRR", "GP", "POD",
            "UNet", "FNO", "DeepONet", "MLP")
EXT = "external_minimum"
MINIMA = (stats.BEST, EXT)


def _load(root, primary):
    raw = audit._read(root / "seal.json")
    seal = json.loads(raw, object_pairs_hook=_unique)
    raw_stamp = audit._read(root / "scored.json")
    stamp = json.loads(raw_stamp, object_pairs_hook=_unique)
    digest = _sha(raw)
    _check(stamp["seal"] == digest, "scores from a different seal")
    tasks, arms, seeds = (seal[k] for k in ("tasks", "arms", "seeds"))
    _check(primary in arms and not set(arms).intersection(MINIMA), "invalid primary or method")
    _check(set(EXTERNAL) <= set(arms), "missing external controls")
    arms = [primary] + [a for a in arms if a != primary]
    scores, deltas = {}, {}
    found = {}
    for folder in ("scores", "deltas"):
        data, pins, _ = stats._read(root / folder, tasks, arms, seeds)
        found.update({folder+"/"+k: v for k,v in pins.items()})
        (scores if folder == "scores" else deltas).update(data)
    _check(len(scores) == stamp["forecasts"] == len(seal["forecasts"]),
           "forecast count mismatch")
    for key, row in scores.items():
        t, a, s = key
        name = f"{t}.{a}.{s}.npz"
        _check(name in seal["forecasts"], "missing sealed prediction " + name)
        path = root / "raw" / name
        pin, packet = audit._npz(path, ("errors", "delta", "group"))
        found["raw/"+name] = pin
        groups = audit._groups(packet["group"], name)
        _check(_sha(_encode(groups)) == seal["groups"][t]["sha256"] and
               len(groups) == seal["groups"][t]["count"] == stamp["labels"][t]["objects"],
               "raw group mismatch " + name)
        i, _, units, pairs, block = audit._pairing(t, groups)
        for r, folder, ids, values in ((row, "scores", units, packet["errors"]),
                                      (deltas[key], "deltas", pairs, packet["delta"])):
            _check(r["seal"] == digest and r["metric"] == folder and
                   r["panel"] == seal["panels"][t] and r["groups"] == ids and
                   r["budget"] == seal["budgets"][t] and r["seconds"] <= r["budget"]
                   and r["steps"] in (0, seal["steps"]), "receipt mismatch " + name)
            _check(values.shape == (len(ids)*block,) and np.isfinite(values).all() and
                   (values >= 0).all() and np.allclose(values.reshape(-1, block).mean(1),
                   r["errors"], rtol=1.e-13, atol=0.), "wrong aggregation " + name)
        _check(len(i) == stamp["labels"][t]["pairs"] and
               all(row[k] == deltas[key][k] for k in
                   ("seconds", "inference", "steps", "params", "budget")), "inconsistent costs")
    _check(found == stamp["receipts"] and
           {"raw/"+p.name for p in (root / "raw").glob("*.npz")} ==
           {k for k in found if k.startswith("raw/")}, "receipt inventory or digest mismatch")
    return tasks, arms, seeds, scores, deltas, dict(seal=digest, scored=_sha(raw_stamp))


def _draw(task, values, weights):
    """Use a single object stream for the three aligned climate series."""
    stream = 0 if task in audit.EARTH else 1+int(_sha(task.encode())[:8], 16)
    return stats._draw(values, weights, np.random.default_rng([stats.BOOT, stream]))


def _prepare(data, tasks, arms, seeds, draws, two_year=False):
    weights = np.random.default_rng(stats.BOOT).multinomial(
        len(seeds), np.full(len(seeds), 1./len(seeds)), size=draws)/len(seeds)
    maximum = np.zeros(draws)
    cells, costs = {}, []
    for t in tasks:
        runs = [[data[t, a, s] for s in seeds] for a in arms]
        v = np.array([[r["errors"] for r in jobs] for jobs in runs], dtype=float)
        if two_year and t in audit.EARTH:
            v = v.reshape(*v.shape[:2], -1, 2).mean(-1)
        objects = v.shape[2]
        seed_mean = v.mean(2)
        mean = v.mean((1, 2))
        boot = _draw(t, v, weights) if min(v.shape[1:]) > 1 else None
        for j, a in enumerate(arms):
            jobs = runs[j]
            costs.append(dict(task=t, arm=a, objects=objects, seeds=len(seeds), error=mean[j],
                              budget=jobs[0]["budget"], over_budget=0, max_overrun_seconds=0.,
                              distinct_predictions=len({r["distinct"] for r in jobs}),
                              identical_error_vectors=bool(np.all(v[j] == v[j, 0])),
                              **{k: float(np.mean([r[k] for r in jobs]))
                                 for k in ("seconds", "inference", "steps", "params")}))
            if not j:
                continue
            ratio = stats._ratio(mean[0], mean[j])
            sample = scale = None
            if boot is not None and (boot[:, j] > 0.).all() and (boot[:, 0] > 0.).all():
                sample = boot[:, 0]/boot[:, j]
                center = np.log(sample)-math.log(ratio)
                scale = float(center.std(ddof=1))
                if scale > 1.e-12:
                    maximum = np.maximum(maximum, np.abs(center)/scale)
                else:
                    scale = 0.
            left = v[0].mean(0)
            right = v[j].mean(0)
            cells[t, a] = dict(control=a, primary_error=mean[0], control_error=mean[j],
                               ratio=ratio, scale=scale, sample=sample, objects=objects,
                               object_wins=int((left < right).sum()), object_ties=int((left == right).sum()),
                               x=seed_mean[0], y=seed_mean[j])
    critical = float(np.quantile(maximum, .95))
    for cell in cells.values():
        for k, sign in (("sim_lo95", -1.), ("sim_hi95", 1.)):
            scale = cell["scale"]
            cell[k] = None if scale is None else cell["ratio"]*math.exp(sign*critical*scale)
    return cells, costs, critical


def _row(cells, task, primary, comparison, controls):
    options = [cells[task, a] for a in controls]
    winner = min(options, key=lambda c: (c["control_error"], c["control"]))
    ratio = winner["ratio"]
    # Minimizing the denominator is equivalent to maximizing the ratio.
    sample = (np.maximum.reduce([c["sample"] for c in options])
              if all(c["sample"] is not None for c in options) else None)
    lo, hi = stats._limits(sample)
    x, y = winner["x"], winner["y"]
    labels = dict(task=task, primary=primary, comparison=comparison, control=winner["control"])
    result = dict(**labels, **{k: winner[k] for k in
                  ("objects", "primary_error", "control_error", "ratio", "object_wins", "object_ties")},
                  seeds=len(x), seed_wins=int((x < y).sum()), seed_ties=int((x == y).sum()),
                  gain_pct=None if ratio is None else 100.*(1.-ratio), lo95=lo, hi95=hi,
                  **{k: stats._aggregate([c[k] for c in options], max)
                     for k in ("sim_lo95", "sim_hi95")})
    return result, labels, sample, x, y


def _tables(data, tasks, arms, seeds, draws, two_year=False):
    cells, costs, critical = _prepare(data, tasks, arms, seeds, draws, two_year)
    contrasts, per_seed, ratios = [], [], []
    main = arms[0]
    sets = {stats.BEST: arms[1:], EXT: [a for a in EXTERNAL if a != main]}
    sets.update({a: [a] for a in arms[1:]})
    for comparison, controls in sets.items():
        rows, samples, repeats = [], [], []
        for t in tasks:
            row, labels, sample, x, y = _row(cells, t, main, comparison, controls)
            contrasts.append(row)
            rows.append(row)
            samples.append(sample)
            repeats.append([stats._ratio(l, r) for l, r in zip(x, y)])
            for i, seed in enumerate(seeds):
                left, right = data[t, main, seed], data[t, row["control"], seed]
                per_seed.append(dict(**labels, seed=seed, primary_error=x[i], control_error=y[i],
                                     ratio=repeats[-1][i], budget=left["budget"],
                                     outcome="win" if x[i] < y[i] else ("loss" if x[i] > y[i] else "tie"),
                                     primary_overrun=0., control_overrun=0.,
                                     **{side+"_"+k: r[k] for side, r in
                                        (("primary", left), ("control", right))
                                        for k in ("seconds", "inference", "steps", "params")}))
        for metric, func in (("geometric", stats._gmean), ("arithmetic", lambda v: np.mean(v, axis=0))):
            ratio = stats._aggregate([r["ratio"] for r in rows], func)
            lo, hi = stats._limits(func(np.stack(samples))
                                   if all(s is not None for s in samples) else None)
            ratios.append(dict(primary=main, comparison=comparison, metric=metric, tasks=len(tasks),
                               wins=sum(r["primary_error"] < r["control_error"] for r in rows),
                               ties=sum(r["primary_error"] == r["control_error"] for r in rows),
                               ratio=ratio, gain_pct=None if ratio is None else 100.*(1.-ratio),
                               lo95=lo, hi95=hi,
                               **{k: stats._aggregate([r[k] for r in rows], func)
                                  for k in ("sim_lo95", "sim_hi95")},
                               **{f"ratio_{s}": stats._aggregate([v[i] for v in repeats], func)
                                  for i, s in enumerate(seeds)}))
    return dict(contrasts=contrasts, costs=costs, ratios=ratios, per_seed=per_seed), critical


def _csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _blocks(tables, mode, years):
    for table in ("contrasts", "ratios"):
        for row in tables[table]:
            if row["comparison"] in MINIMA:
                yield dict(mode=mode, years=years, task=row.get("task", "all"),
                           metric=row.get("metric", "ratio"), comparison=row["comparison"],
                           control=row.get("control", ""), units=row.get("objects", row.get("tasks")),
                           **{k: row[k] for k in ("ratio", "gain_pct", "lo95", "hi95",
                                                  "sim_lo95", "sim_hi95")})


def review(root, primary="Resolve", draws=10000, out=None):
    root = Path(root)
    out = Path(out) if out else root / "report"
    _check(not out.exists() and type(draws) is int and draws >= 100, "fresh output and >=100 draws required")
    tasks, arms, seeds, scores, deltas, pins = _load(root, primary)
    stamp = dict(**pins, tasks=tasks, arms=arms, seeds=seeds, primary=primary, draws=draws,
                 bootstrap_seed=stats.BOOT, receipts=len(scores), over_budget=0, budget_ok=True,
                 max_overrun_seconds=0., simultaneous_family=len(tasks)*(len(arms)-1),
                 synchronized=[t for t in tasks if t in audit.EARTH], external=list(EXTERNAL),
                 code_sha256=_sha(Path(__file__).read_bytes()), stats_sha256=_sha(Path(stats.__file__).read_bytes()),
                 numpy=np.__version__)
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"report"
        stage.mkdir()
        blocks = []
        for mode, data, years in (("abs", scores, 1), ("delta", deltas, 2)):
            dest = stage / mode
            dest.mkdir()
            tables, critical = _tables(data, tasks, arms, seeds, draws)
            for name, rows in tables.items():
                _csv(dest / (name+".csv"), rows)
            blocks.extend(_blocks(tables, mode, years))
            info = dict(stamp, metric=mode, climate_years_per_block=years, critical_value=critical)
            notes = [
                "", "", "## Climate dependence and external controls", "",
                f"Climate systems share the same calendar draws in blocks of {years} year(s). "
                "Each difference compares the same month across two adjacent years. "
                "Other tasks resample their own objects or disjoint pairs independently.",
                "The external_minimum excludes project ablations. Its eligible methods are "
                +", ".join(a for a in EXTERNAL if a != primary)+".",
                "The blocks table also reports a two-year sensitivity analysis for absolute errors. "
                "Only five nonoverlapping two-year blocks are available. Intervals are approximate.",
                "Each metric and block length defines a separate simultaneous family.",
            ]
            (dest / "summary.md").write_text(stats._summary(tables, info)+"\n".join(notes)+"\n",
                                              encoding="utf8")
            info["output_sha256"] = {p.name: _sha(p.read_bytes()) for p in dest.iterdir()}
            audit._json(dest / "audit.json", info)
        if stamp["synchronized"]:
            sensitivity, critical = _tables(scores, tasks, arms, seeds, draws, two_year=True)
            stamp["two_year_critical"] = critical
            blocks.extend(_blocks(sensitivity, "abs", 2))
        _csv(stage / "blocks.csv", blocks)
        stamp["output_sha256"] = {p.relative_to(stage).as_posix(): _sha(p.read_bytes())
                                  for p in stage.rglob("*") if p.is_file()}
        audit._json(stage / "audit.json", stamp)
        stage.rename(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--primary", default="Resolve")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--out", type=Path)
    print(review(**vars(parser.parse_args())))
