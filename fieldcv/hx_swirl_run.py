"""Development-only HX pressure study. One CPU, batches of up to 16 objects."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import hx_swirl
from .hx_experiment import fingerprint, fit as previous, pins as base_pins
from .hxldc_center import center, paths, panel, reference, digest
from .hxldc_challenge import partition


PRIMARY = hx_swirl.PRIMARY
ARMS = hx_swirl.ARMS + ("no_mode", "matched", "end_stretch_point_wall", "adaptive")
SEEDS = (61331, 61333, 61339, 61343, 61357, 61363, 61379, 61381)
PANELS = {"discovery": (0, 16), "repeat": (16, 96), "previous_half": (96, 154)}
CAP = 60.
LOCKED = "62fc16a193f969b4391e866f12cdab7ba42047de2dcd518f21e2d6135f1835d7"


def pins():
    codes = {**base_pins(), "hx_swirl": digest(Path(hx_swirl.__file__)),
             "hx_swirl_run": digest(Path(__file__))}
    if codes["hx_swirl"] != LOCKED:
        raise ValueError("locked shape prior changed")
    return codes


def load(root):
    a, b, c = paths(root, "HX")
    with np.load(a, allow_pickle=False) as train:
        x, q, y, g = (train[k] for k in ("x", "q", "y", "group"))
    if len(set(g)) != len(x) or x.shape != (1082, 100, 5) or q.shape != (40, 2) or center(q).any():
        raise ValueError("unexpected exterior support")
    with np.load(b, allow_pickle=False) as sparse, np.load(c, allow_pickle=False) as dense:
        vg = dense["group"]
        X = dense["x"]
        if (len(set(vg)) != len(vg) or len(vg) != 154 or set(g) & set(vg)
                or not np.array_equal(vg, sparse["group"]) or not np.array_equal(X, sparse["x"])):
            raise ValueError("overlap or mismatched development views")
        first, other = partition(vg)
        order = first+other
        loc = dense["q"]
        take = center(loc)
        if take.sum() != 627:
            raise ValueError("center mask changed")
        query = panel(X[order], loc[take])
        truth = dense["y"][order][:, take].copy()
    support = dict(panel(x, q), y=y)
    sd = y.std((0, 1), dtype=float).clip(1.e-7)
    return support, query, truth, sd, vg[order]


def evaluate(s, z, arm, axis):
    """Independent wall-clock times, excluding never-used conventional arms."""
    if arm in hx_swirl.ARMS:
        t = perf_counter()
        pred, info = hx_swirl.predict(s, z, arm)
        return pred, perf_counter()-t, info
    return previous(s, z, axis, arm)


def record(pred, truth, sd, info, elapsed):
    if (pred.shape != truth.shape or not np.isfinite(pred).all() or
            not 0. < elapsed <= CAP):
        raise ValueError("budget, shape or numerical failure")
    residual = (pred-truth)/sd
    groups = np.sqrt(np.square(residual).mean((1, 2)))
    channel = np.sqrt(np.square(residual).mean(1))
    details = {}
    for d in info:
        for key in ("slope", "incident_pressure", "increment", "fast_r2", "rigid_r2"):
            if key in d:
                details.setdefault(key, []).extend(d[key])
    for v in details.values():
        if len(v) != len(groups):
            raise ValueError("incomplete diagnostics")
    return dict(seconds=elapsed, groups=groups.tolist(), rmse=float(groups.mean()),
                channel=channel.tolist(), bias=residual.mean((0, 1)).tolist(),
                diag=details, gap=info[0].get("gap"))


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    files = paths(root, "HX")
    plan = dict(primary=PRIMARY, arms=ARMS, seeds=SEEDS, discovery_seed=95009, panels=PANELS,
                hashes=[digest(f) for f in files], pins=pins(), references=16, sites=40,
                sensors=0, nodes=627, cap_seconds=CAP, batch=16, threads=1,
                scope="exploratory, repeated dev objects. First 16 used to design shape priors. "
                      "No center targets enter support fit. All objects share the same geometry.")
    (out/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    train, query, labels, sd, groups = load(root)
    with (out/"rows.jsonl").open("x", encoding="utf-8") as f:
        for i, seed in enumerate((95009,)+SEEDS):
            start = perf_counter()
            s = reference(train, seed, "full")
            for label, (lo, hi) in PANELS.items():
                if (i == 0) != (label == "discovery"):
                    continue
                z = {k: v[lo:hi] for k, v in query.items()}
                names = [sha256(str(k).encode()).hexdigest()[:16] for k in groups[lo:hi]]
                signature = fingerprint(s["x"], s["q"], s["y"], z["x"], z["q"])
                meta = dict(panel=label, seed=seed, order=names, inputs=signature, n=hi-lo)
                order = np.random.default_rng([seed, lo]).permutation(ARMS)
                scores = {}
                for arm in order:
                    preds, info = [], []
                    elapsed = 0.
                    for k in range(0, hi-lo, 16):
                        sub = {key: v[k:k+16] for key, v in z.items()}
                        pred, dt, diag = evaluate(s, sub, str(arm), i % 2)
                        preds.append(pred)
                        info.append(diag)
                        elapsed += dt
                    row = record(np.concatenate(preds), labels[lo:hi], sd, info, elapsed)
                    scores[str(arm)] = row["rmse"]
                    f.write(json.dumps(dict(arm=str(arm), **meta, **row), allow_nan=False)+"\n")
                    f.flush()
                print(seed, label, round(perf_counter()-start, 1),
                      *(f"{m}={scores[m]:.4f}" for m in (PRIMARY, "mirror", "no_mode", "matched")),
                      flush=True)
    if plan["pins"] != pins() or plan["hashes"] != [digest(f) for f in files]:
        raise ValueError("sources changed during run")
    (out/"complete").write_text("ok", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.root, args.out)
