"""Equal-family review of the seven sealed reconstruction tasks.

    python -m ident.families ROOT --primary Resolve --draws 10000

The unit of resampling is an object, a disjoint pair or a climate block.
Each object's repeated training seeds are averaged before the main draw.
The climate variables share dates. The denominator is reselected among
ten external controls within each task and each bootstrap replicate.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import audit, review
from .audit import _check, _sha
from unified import stats


FAMILIES = {"climate": audit.EARTH, "Solid": ("Solid",), "Acoustic": ("Acoustic",),
            "RB": ("RB",), "CFD": ("CFD",)}
TASKS = tuple(t for family in FAMILIES.values() for t in family)
OWNER = {t: k for k, family in FAMILIES.items() for t in family}


def _relative(v, controls):
    """Every leading coordinate is an independent comparator selection."""
    eligible = v[..., controls]
    best = eligible.min(-1, keepdims=True)
    _check(np.isfinite(v).all() and (best > 0).all(), "nonpositive denominator in relative error")
    return v/best


def _task(data, task, arms, seeds, draws, mode):
    v = np.array([[data[task, a, s]["errors"] for s in seeds] for a in arms], dtype="f8")
    _check(v.ndim == 3 and v.shape[2] >= 2, "need repeated object groups " + task)
    controls = [arms.index(a) for a in sorted(review.EXTERNAL)]
    # A single draw per object. The averaged seed axis is retained only
    # to use the same object generator as the paired review.
    values = v.mean(1, keepdims=True)
    fixed = np.ones((draws, 1))
    sample = review._draw(task, values, fixed)
    blocks = sample
    if task in audit.EARTH and mode == "abs":
        paired = values.reshape(len(arms), 1, -1, 2).mean(-1)
        blocks = review._draw(task, paired, fixed)
    # Sensitivity to training variation uses shared seed indices. This
    # resamples repeats as a crossed axis without multiplying object counts.
    ns = len(seeds)
    weights = np.random.default_rng(stats.BOOT).multinomial(ns, np.full(ns, 1./ns),
                                                            size=draws)/ns
    crossed = review._draw(task, v, weights)
    by_seed = v.mean(2).T
    point = by_seed.mean(0)
    winner = controls[np.argmin(point[controls])]
    dropped = np.stack([np.delete(by_seed, i, axis=0).mean(0) for i in range(ns)])
    result = {k: _relative(a, controls) for k, a in (
        ("ratio", point), ("draw", sample), ("block", blocks), ("crossed", crossed),
        ("seed", by_seed), ("omit", dropped))}
    result["fixed"] = by_seed / by_seed[:, winner, None]
    info = dict(n=v.shape[2], error=point, winner=arms[winner], best=point[winner],
                selection=float(np.mean(np.argmin(sample[:, controls], axis=1) == controls.index(winner))),
                hashes=[len({data[task, a, s]["distinct"] for s in seeds}) for a in arms])
    return result, info


def _pool(parts):
    """Arithmetic means of task ratios, and then means of family ratios."""
    return {k: np.mean([p[k] for p in parts], axis=0) for k in parts[0]}


def _summarize(values, arm, col, mode, level, unit, seeds):
    point = float(values["ratio"][col])
    seed = values["seed"][:, col]
    fixed = values["fixed"][:, col]
    omitted = values["omit"][:, col]
    lo, hi = stats._limits(values["draw"][:, col])
    blo, bhi = stats._limits(values["block"][:, col])
    slo, shi = stats._limits(values["crossed"][:, col])
    keys = dict(mode=mode, level=level, unit=unit, arm=arm)
    row = dict(**keys, ratio=point, gain_pct=100.*(1.-point), lo95=lo, hi95=hi,
               block_lo95=blo, block_hi95=bhi, crossed_lo95=slo, crossed_hi95=shi,
               seeds=len(seed), seed_wins=int((seed < 1.).sum()), seed_ties=int((seed == 1.).sum()),
               fixed_seed_wins=int((fixed < 1.).sum()), seed_min=float(seed.min()),
               seed_max=float(seed.max()), omit_seed_min=float(omitted.min()),
               omit_seed_max=float(omitted.max()), all_intervals_favor=bool(max(hi, bhi, shi) < 1.),
               all_seeds_favor=bool((seed < 1.).all()))
    repeats = [dict(**keys, seed=s, ratio=seed[i], fixed_ratio=fixed[i], win=int(seed[i] < 1.),
                    omit_ratio=omitted[i]) for i, s in enumerate(seeds)]
    return row, repeats


def _tables(data, mode, arms, seeds, draws):
    _check(len(seeds) > 1, "seed sensitivity requires at least two training seeds")
    tasks, info = {}, {}
    for task in TASKS:
        tasks[task], info[task] = _task(data, task, arms, seeds, draws, mode)
    families = {family: _pool([tasks[t] for t in members]) for family, members in FAMILIES.items()}
    macro = _pool(list(families.values()))
    tables = {k: [] for k in ("task", "family", "aggregate", "seeds", "leave")}
    for level, parts in (("task", tasks), ("family", families), ("aggregate", {"macro": macro})):
        for key, values in parts.items():
            for j, arm in enumerate(arms):
                row, repeats = _summarize(values, arm, j, mode, level, key, seeds)
                tables["seeds"].extend(repeats)
                if level == "task":
                    meta = info[key]
                    row.update(task=key, family=OWNER[key], objects=meta["n"],
                               task_weight=1./len(FAMILIES)/len(FAMILIES[OWNER[key]]),
                               error=meta["error"][j], control=meta["winner"],
                               control_error=meta["best"], control_selection_rate=meta["selection"],
                               distinct_predictions=meta["hashes"][j])
                else:
                    members = FAMILIES[key] if level == "family" else TASKS
                    row.update(tasks=len(members), task_wins=sum(int(tasks[t]["ratio"][j] < 1.)
                                                               for t in members))
                    if level == "family":
                        row.update(family=key, family_weight=1./len(FAMILIES))
                    else:
                        row.update(families=len(families),
                                   family_wins=sum(int(p["ratio"][j] < 1.) for p in families.values()))
                tables[level].append(row)
    for omitted in families:
        left = _pool([v for key,v in families.items() if key != omitted])
        for j, arm in enumerate(arms):
            lo, hi = stats._limits(left["draw"][:, j])
            tables["leave"].append(dict(mode=mode, arm=arm, omitted_family=omitted,
                                        ratio=left["ratio"][j], lo95=lo, hi95=hi))
    for j, row in enumerate(tables["aggregate"]):
        ratios = [r["ratio"] for r in tables["leave"] if r["arm"] == arms[j]]
        row.update(omit_family_min=min(ratios), omit_family_max=max(ratios),
                   all_omissions_favor=bool(max(ratios) < 1. and row["omit_seed_max"] < 1.))
    return tables


def _summary(tables, meta):
    rows = ["# Five-family reconstruction review", "",
            f"Primary method **{meta['primary']}**. Ratios below one favor this method. "
            "Each task uses the lowest mean error among the ten external controls. "
            "That retrospective choice is repeated in every draw. The three climate "
            "variables each receive 1/15 weight. Every other task receives 1/5.", "",
            "|Error|Family|Ratio|95% interval|Two-year check|Seed wins|",
            "|---|---|---:|---:|---:|---:|"]
    for mode in ("abs", "delta"):
        for r in tables["family"] + tables["aggregate"]:
            if r["arm"] == meta["primary"] and r["mode"] == mode:
                rows.append(f"|{mode}|{r['unit']}|{r['ratio']:.4f}|"
                            f"{r['lo95']:.4f} to {r['hi95']:.4f}|"
                            f"{r['block_lo95']:.4f} to {r['block_hi95']:.4f}|"
                            f"{r['seed_wins']}/{r['seeds']}|")
    rows.extend(["", "## Interpretation", "",
                 f"The {meta['draws']:,} paired draws resample independent object groups "
                 "after averaging repeated seeds for each object. The climate tasks share "
                 "calendar draws. Absolute errors use years and the sensitivity check pairs "
                 "adjacent years. Differences already use five two-year blocks.",
                 "The five families are fixed. Inference concerns these systems only. "
                 "Intervals are pointwise percentile intervals. With five climate blocks, "
                 "they provide only limited evidence about temporal uncertainty.",
                 "Seed wins use the best external control reselected within each seed. "
                 "Fixed-control wins use the winner selected across all seeds. Both counts "
                 "are descriptive. The crossed sensitivity also resamples a shared seed axis.",
                 "The leave table omits one whole family at a time. The seeds table includes "
                 "each seed and the result after omitting that seed and reselecting the controls."])
    return "\n".join(rows)+"\n"


def report(root, primary="Resolve", draws=10000, out=None):
    root = Path(root)
    out = Path(out) if out else root / "families"
    _check(type(draws) is int and draws >= 100 and not out.exists(), "fresh output and >=100 draws needed")
    tasks, arms, seeds, scores, deltas, pins = review._load(root, primary)
    _check(set(tasks) == set(TASKS), "five-family analysis requires all seven systems")
    results = _tables(scores, "abs", arms, seeds, draws)
    for key, rows in _tables(deltas, "delta", arms, seeds, draws).items():
        results[key].extend(rows)
    stamp = dict(**pins, primary=primary, arms=arms, seeds=seeds, families=FAMILIES,
                 external=review.EXTERNAL, draws=draws, bootstrap_seed=stats.BOOT,
                 sampling="paired object groups after averaging seeds, synchronized climate dates",
                 intervals="pointwise 95% bootstrap percentiles conditional on fixed families",
                 code={p.name: _sha(p.read_bytes()) for p in
                       (Path(__file__), Path(review.__file__), Path(audit.__file__), Path(stats.__file__))},
                 numpy=np.__version__)
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        for key, rows in results.items():
            review._csv(stage / (key+".csv"), rows)
        (stage / "summary.md").write_text(_summary(results, stamp), encoding="utf8")
        stamp["output_sha256"] = {p.name: _sha(p.read_bytes()) for p in stage.iterdir()}
        audit._json(stage / "audit.json", stamp)
        stage.rename(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--primary", default="Resolve")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--out", type=Path)
    print(report(**vars(parser.parse_args())))
