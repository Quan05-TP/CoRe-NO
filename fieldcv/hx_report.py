"""Validate HX paired panels, report locked primary and diagnostic ablation."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

from .hx_experiment import (ARMS, HARD, LAYOUTS, OUTER, PRIMARY, SEEDS, digest,
                            paths, pins, reference, panel, center)
from .hx_deficit import SPECS, basis


def panels(root, out):
    codes = pins()
    hashes = [digest(f) for f in paths(root, "HX")]
    seeds = dict(outer=OUTER, center=SEEDS, challenge=HARD)
    for name, phases in (("outer", ["outer"]), ("audit", ["center", "challenge"])):
        folder = out / name
        plan = json.loads((folder/"plan.json").read_text())
        if ((folder/"complete").read_text() != "ok" or plan["pins"] != codes or
                plan["hashes"] != (hashes[:1] if name == "outer" else hashes) or
                plan["phases"] != phases or plan["arms"] != list(ARMS) or
                plan["primary"] != PRIMARY or plan["references"] != 16 or
                plan["sensors"] != 0 or plan["simplex_steps"] != 320 or
                plan["cap_seconds"] != 60 or
                plan["seeds"] != {k: list(v) for k, v in seeds.items()}):
            raise ValueError("source, plan or input mismatch")
        expected = {(p, l, s, m) for p in phases for l, s, m in
                    product(LAYOUTS[p], seeds[p], ARMS)}
        data, meta, orders = {}, {}, {}
        for r in map(json.loads, (folder/"rows.jsonl").read_text().splitlines()):
            k = r["phase"], r["layout"], r["seed"], r["arm"]
            expected.remove(k)
            phase, label, seed, _ = k
            count = dict(outer=16, center=96, challenge=58)[phase]
            n = dict(full=627, fixed=627, complement=627, half=128,
                     hide4=4, hide8=8, hide12=12)[label]
            labels = {"full": 40, "fixed": 20, "complement": 20,
                      "hide4": 36, "hide8": 32, "hide12": 28}
            fields = tuple(r[t] for t in ("inputs", "order", "labels", "queries", "axis", "upper"))
            i = seeds[phase].index(seed)
            if (fields != meta.setdefault(k[:3], fields) or r["axis"] != i % 2 or
                    r["upper"] != ((i//2) % 2 if phase == "challenge" else None) or
                    r["queries"] != n or (label in labels and r["labels"] != labels[label]) or
                    not 0. < r["seconds"] <= 60 or len(r["groups"]) != count or
                    not np.isfinite(r["groups"]).all() or min(r["groups"]) < 0. or
                    not np.isclose(r["rmse"], np.mean(r["groups"]), atol=1.e-10, rtol=0) or
                    (phase != "outer" and orders.setdefault(phase, r["order"]) != r["order"])):
                raise ValueError(f"unpaired or invalid row {k}")
            data[k] = r
        if expected:
            raise ValueError("incomplete rows")
        for phase in phases:
            for label in LAYOUTS[phase]:
                yield phase, label, {m: [data[phase, label, s, m] for s in seeds[phase]] for m in ARMS}


def paired(phase, label, rows):
    """Outer objects differ per draw. Only resample seeds for that panel."""
    rng = np.random.default_rng(97373)
    x = {m: np.array([r["groups"] for r in runs]) for m, runs in rows.items()}
    n, k = x[PRIMARY].shape
    u = rng.multinomial(n, np.ones(n)/n, 10000)/n
    v = (np.full((len(u), k), 1./k) if phase == "outer" else
         rng.multinomial(k, np.ones(k)/k, len(u))/k)
    sample = {m: ((u@d)*v).sum(1) for m, d in x.items()}
    for m, runs in rows.items():
        rec = dict(phase=phase, layout=label, arm=m, seeds=n, objects_per_seed=k,
                   rmse=float(x[m].mean()), seconds=np.mean([r["seconds"] for r in runs]),
                   max_seconds=max(r["seconds"] for r in runs))
        for key in ("channels", "bias"):
            for j, val in enumerate(np.mean([r[key] for r in runs], axis=0)):
                rec[f"{key}_{j}"] = val
        for method in (PRIMARY, "no_mode"):
            pct = 100.*(1.-sample[method]/sample[m])
            rec[method+"_gain"] = 100.*(1.-x[method].mean()/x[m].mean())
            rec[method+"_lo"], rec[method+"_hi"] = np.quantile(pct, [.025, .975])
            rec[method+"_seed_wins"] = np.sum(x[method].mean(1) < x[m].mean(1))
            rec[method+"_object_wins"] = (None if phase == "outer" else
                                          np.sum(x[method].mean(0) < x[m].mean(0)))
        yield rec


def geometry(root, rows):
    """Quantify prior amplification without any target response access.

    Remove the common quadratic trend on the observed design. Measure the
    energy of a unit residual mode on the query versus reference positions.
    """
    with np.load(root/"HX"/"train.npz", allow_pickle=False) as f:
        train = dict(panel(f["x"], f["q"]), y=f["y"])
    with np.load(root/"HXN"/"val.npz", allow_pickle=False) as f:
        q = f["q"]
    b = 2.*q[center(q)].astype(float)-1.
    for r in rows:
        s = reference(train, r["seed"], r["layout"])
        a = 2.*np.unique(s["q"].reshape(-1, 2), axis=0).astype(float)-1.
        gap = cdist(b, a).min(1)
        for spec, weight in zip(SPECS, r["diag"]["pressure_weights"]):
            X, Z = basis(a, spec), basis(b, spec)
            trend = np.linalg.lstsq(X[:, :-1], X[:, -1], rcond=None)[0]
            ref, target = (u[:, -1]-u[:, :-1]@trend for u in (X, Z))
            ratio = np.sqrt(np.mean(target**2)/np.mean(ref**2))
            yield dict(seed=r["seed"], layout=r["layout"], center=spec[0], width=spec[1],
                       family=spec[2], pressure_weight=weight, rms_ratio=ratio,
                       support_count=len(a), support_radius_min=np.linalg.norm(a, axis=1).min(),
                       gap_median=np.median(gap), gap_max=gap.max(),
                       max_activation_seen=X[:, -1].max()/2, max_activation_query=Z[:, -1].max()/2)


def write(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    scores, geom = [], []
    for phase, label, rows in panels(args.root, args.out):
        scores.extend(paired(phase, label, rows))
        if phase == "center":
            geom.extend(geometry(args.root, rows[PRIMARY]))
    write(args.out/"paired.csv", scores)
    write(args.out/"geometry.csv", geom)


if __name__ == "__main__":
    main()
