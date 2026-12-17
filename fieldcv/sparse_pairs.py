"""Post hoc single-probe sensitivity within physical_pairs' strict sample.

The original search, both sides' registration eligibility, driver score,
train scales and max(1, random-control q90) threshold remain frozen. For
each object independently choose the visible point nearest y=0.5, then
nearest x=0.5, then smaller x, then original index. A mismatched probe
is recorded but not subtracted. No retraining or independent validation.
"""
import os

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .data import _split
from .physical_pairs import identity


def probe(q, w):
    candidates = np.flatnonzero((w > 0) & (q[:, 1] < .5))
    if not len(candidates):
        return None
    x, y = q[candidates].astype(float).T
    order = np.lexsort((candidates, x, abs(x-.5), .5-y))
    return int(candidates[order[0]])


def score(coords, values, scale, driver, hidden, threshold):
    distance = float(np.linalg.norm(coords[0]-coords[1]))
    matched = distance <= .025
    error = (float(np.sqrt(np.mean(((values[0]-values[1])/scale)**2)))
             if matched else None)
    close = matched and max(driver, error) <= .25
    return dict(distance=distance, matched=matched, single_rmse=error, close=close,
                close_hidden_ge_one_sd=close and hidden >= 1.,
                hidden_threshold=threshold,
                hit=None if threshold is None else close and hidden >= threshold)


def registered(path):
    with gzip.open(path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            if row["registered"] == "True":
                yield row


def probes(folder, task, summary):
    data, groups, entities = _split(folder / task, "train")
    q, y, w = data["q"], data["y"], data["w"]
    scale = np.maximum(y[w > 0].std(0, dtype=float), 1.e-7)
    if len(groups) != summary["n"] or not np.array_equal(scale, summary["y_sd"]):
        raise ValueError(f"{task} train data changed")
    result = {}
    for i, (xy, weights) in enumerate(zip(q, w)):
        k = probe(xy, weights)
        if k is not None:
            result[identity(task, i)] = (groups[i], entities[i], k, xy[k].astype(float), y[i, k].astype(float))
    return result, scale


def rows_for(path, panel, objects, scale):
    info = panel["strict"]
    threshold = info["hidden_threshold"]
    if info["policy"] != dict(radius=.025, coverage=.5, near=.25, quantile=.9, far=1.):
        raise ValueError("unexpected strict protocol")
    controls = []
    counts = dict(registered=0, matched=0, close=0, close_hidden_ge_one_sd=0, hit=0)
    for row in registered(path):
        a, b = row["a"], row["b"]
        ga, ea, ia, qa, ya = objects[a]
        gb, eb, ib, qb, yb = objects[b]
        if ga == gb or (ea is not None and ea == eb):
            raise ValueError("non-independent pair")
        driver, hidden = float(row["driver"]), float(row["hidden_rmse"])
        if row["random"] == "True":
            controls.append(hidden)
        result = score((qa, qb), (ya, yb), scale, driver, hidden, threshold)
        counts["registered"] += 1
        for key in ("matched", "close", "close_hidden_ge_one_sd", "hit"):
            counts[key] += int(bool(result[key]))
        yield dict(task=panel["task"], sites=panel["sites"], a=a, b=b,
                   nearest=row["nearest"], random=row["random"], driver=driver,
                   full_visible_rmse=row["visible_rmse"], full_close=row["close"],
                   hidden_rmse=hidden, hidden_common=row["hidden_common"],
                   hidden_coverage=row["hidden_coverage"], hidden_max=row["hidden_max"],
                   index_a=ia, x_a=qa[0], y_a=qa[1], index_b=ib, x_b=qb[0], y_b=qb[1],
                   **result)
    expected = max(1., float(np.quantile(controls, .9))) if len(controls) >= 30 else None
    if (len(controls) != info["calibration_n"] or threshold != expected or
            counts["registered"] != info["union"]["registered"]):
        raise ValueError(f"original registration or calibration changed for {path.name}")
    print(path.name, counts, "threshold", threshold, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--po-root", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.pairs/"summary.json").read_text(encoding="utf-8"))["systems"]
    destination = args.pairs/"single_sensor.csv"
    if destination.exists():
        raise FileExistsError(destination)
    temp = destination.with_suffix(".csv.part")
    with temp.open("x", newline="", encoding="utf-8") as f:
        writer = None
        for task in ("AR", "HX", "LDC", "Lake", "PO"):
            panels = [f"{task}_0", "AR_16"] if task == "AR" else [f"{task}_0"]
            objects, scale = {}, np.asarray(summary[panels[0]]["y_sd"])
            if any(summary[p]["strict"]["union"]["registered"] for p in panels):
                root = args.po_root if task == "PO" else args.root
                objects, scale = probes(root, task, summary[panels[0]])
            for name in panels:
                panel = summary[name]
                if not np.array_equal(panel["y_sd"], scale):
                    raise ValueError("inconsistent train scale")
                path = args.pairs / f"{name}_strict.csv.gz"
                for row in rows_for(path, panel, objects, scale):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
    temp.rename(destination)


if __name__ == "__main__":
    main()
