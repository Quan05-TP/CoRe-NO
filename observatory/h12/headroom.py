"""Post-hoc truth oracles for H12, never deployable predictors.

Run after verifying the score archive:
python -m observatory.h12.headroom RESULTS [summary.csv] [--details choices.csv]

The choice is made ONCE per trajectory after averaging eight RMSEs, never
once per seed. Even the best constant choice uses the evaluated panel's truth.
The bound covers only the recorded outputs, excluding unseen station plans,
new models and ensembles. Gains are ratios of panel means, positive is better.
For policy rows the reference is Active with the named reader. For reader
rows it is gain.Updated with Active. Layout counts always describe the five
recorded policies, even on reader rows where layout is held fixed.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

# Frozen H12 inventory. Reading the public tables only requires NumPy.
TASKS = ("Acoustic", "RB", "CFD", "Maze")
POLICIES = ("Active", "Geometry", "Fixed", "Random", "H11")
PRIMARY = "gain.Updated"
READERS = (PRIMARY, "Trace", "SpectralProbe")
ANALYTIC = ("SpectralProbe", "SpectralPrior", "SpectralFlat", "Cone", "ConeLocal",
            "ConeGlobal", "Trace", "Hold", "Mean", "HistoryMean", "Harmonic",
            "Ridge", "KRR", "AKR", "GP", "DMD", "Conditional", "Tempered", "Aligned")
METHODS = (PRIMARY,) + ANALYTIC + tuple(
    a + ".Updated" for a in ("H11", "H10", "FNO", "ConvGRU", "UNet", "Pool"))


def layout_counts(rows, task, n):
    values = [dict() for _ in range(n)]
    groups = {}
    for r in rows:
        if r["task"] != task:
            continue
        i, policy, layout = int(r["idx"]), r["policy"], int(r["layout"])
        if not (0 <= i < n and 0 <= layout < 8 and policy in POLICIES):
            raise ValueError((task, i, policy, layout))
        if policy in values[i] or groups.setdefault(i, r["group"]) != r["group"]:
            raise ValueError(f"duplicate policy or inconsistent trajectory at {task}/{i}")
        values[i][policy] = layout
    if any(len(v) != len(POLICIES) for v in values):
        raise ValueError(f"incomplete acquisitions for {task}")
    return np.array([len(set(v.values())) for v in values])


def gain(error, reference):
    return 100 * (1 - error / reference) if reference > 0 else ""


def summarize(task, budget, axis, fixed, options, arrays, counts):
    x = np.asarray(arrays, dtype=float)
    if x.shape != (len(options), 8, len(counts)) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError(f"invalid RMSE array for {task}/{budget}/{axis}/{fixed}")
    means = x.mean(axis=1)
    best = means.mean(axis=1).argmin()
    choice = means.argmin(axis=0)  # exact ties favor the reference then menu order
    oracle = means.min(axis=0)
    ref, constant = means[0].mean(), means[best].mean()
    meta = dict(analysis="posthoc_truth_only_not_deployable", task=task, budget=budget,
                vary=axis, fixed=fixed, reference=options[0])
    summary = dict(**meta, n=len(counts), options=len(options),
                   mean_distinct_layouts=counts.mean(),
                   **{f"n_layouts_{k}": int((counts == k).sum()) for k in range(1, 6)},
                   reference_rmse=ref, best_constant=options[best], best_constant_rmse=constant,
                   constant_gain_pct=gain(constant, ref), oracle_rmse=oracle.mean(),
                   oracle_gain_pct=gain(oracle.mean(), ref),
                   oracle_vs_constant_pct=gain(oracle.mean(), constant))
    details = [dict(**meta, idx=i, distinct_layouts=counts[i], reference_rmse=means[0, i],
                    best_constant=options[best], constant_rmse=means[best, i],
                    oracle_choice=options[j], oracle_rmse=oracle[i]) for i, j in enumerate(choice)]
    return summary, details


def analyze(archive, rows):
    summary, details = [], []
    for task in TASKS:
        counts = layout_counts(rows, task, 64)
        for budget in ("clock", "steps"):
            for reader in READERS:
                x = [archive[f"{budget}.{p}.{task}.{reader}"] for p in POLICIES]
                row, detail = summarize(task, budget, "policy", reader, POLICIES, x, counts)
                summary.append(row)
                details.extend(detail)
            x = [archive[f"{budget}.Active.{task}.{a}"] for a in METHODS]
            row, detail = summarize(task, budget, "reader", "Active", METHODS, x, counts)
            summary.append(row)
            details.extend(detail)
    return summary, details


def write(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("summary", nargs="?", type=Path)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    with (args.results / "acquisition.csv").open(encoding="utf8", newline="") as f:
        acquisitions = list(csv.DictReader(f))
    with np.load(args.results / "center.npz", allow_pickle=False) as archive:
        summary, details = analyze(archive, acquisitions)
    if args.summary is None:
        write(sys.stdout, summary)
    for path, rows in ((args.summary, summary), (args.details, details)):
        if path is not None:
            with path.open("x", encoding="utf8", newline="") as stream:
                write(stream, rows)


if __name__ == "__main__":
    main()
