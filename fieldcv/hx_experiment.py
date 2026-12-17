"""Single CPU exploration on the HX exterior and previously used dev panels.

No training or scoring path references the formal test set. The primary,
ablations and seeds are fixed before either dense center panel is scored.
"""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .hxldc_center import (center, conventional, digest, error, load, panel,
                            paths, reference)
from .hxldc_challenge import dataset, half, pins as base_pins
from . import block_bridge, hx_deficit, hxldc_operator


SEEDS = (49003, 49009, 49019, 49031, 49037, 49043, 49057, 49069, 49081, 49103, 49109, 49121)
HARD = (49307, 49331, 49333, 49339, 49363, 49367, 49369, 49391, 49393, 49409, 49411, 49417)
OUTER = (49523, 49529, 49531, 49537)
PRIMARY = hx_deficit.PRIMARY
ARMS = (PRIMARY, "point", "no_mode", "end_stretch_point_wall", "matched", "adaptive")
LAYOUTS = {"outer": ("hide4", "hide8", "hide12"),
           "center": ("full", "fixed", "complement"),
           "challenge": ("half",)}


def pins():
    names = ("hx_deficit", "hx_experiment", "continuation", "kernel", "patches",
             "external", "driver_basis", "study", "block_data", "spatial_data")
    codes = {k: digest(Path(__file__).with_name(k+".py")) for k in names}
    return {**base_pins(), **codes}


def fit(s, z, axis, arm):
    if set(z) != {"x", "xm", "q", "w", "sx", "sy"} or z["sy"].size:
        raise ValueError("no target fields or stations permitted")
    t = perf_counter()
    if arm in (PRIMARY, "point", "no_mode"):
        pred, diag = hx_deficit.predict(s, z, "point" if arm == "point" else "annulus",
                                        mode=arm != "no_mode")
        return pred, perf_counter()-t, diag
    if arm == "end_stretch_point_wall":
        for name, pred in hxldc_operator.one_fit(s, z, axis, trace=True):
            if name == "stretch_point_wall":
                return pred, perf_counter()-t, {}
    if arm == "matched":
        name, pred, info = next(block_bridge.evaluate(s, z, 0, axis))
        if name != arm:
            raise ValueError("control family changed")
        return pred, perf_counter()-t, dict(atoms=info["atoms"])
    if arm == "adaptive":
        for name, pred, seconds in conventional(s, z):
            if name == arm:
                return pred, seconds, {}
    raise ValueError(arm)


def outer(train, seed, n):
    """Draw held-out objects and omit all their innermost sites in the support."""
    perm = np.random.default_rng(seed).permutation(len(train["x"]))
    ids = perm[16:32]
    q = train["q"][0]
    order = np.argsort(np.sum((q-.5)**2, axis=1), kind="stable")
    omit, keep = order[:n], order[n:]
    s = reference(train, seed, "full")
    s = dict(s, q=s["q"][:, keep], y=s["y"][:, keep], w=np.full((16, len(keep)), 1./len(keep)))
    z = panel(train["x"][ids], q[omit])
    return s, z, train["y"][ids][:, omit], ids


def scenarios(root, phase):
    if phase == "outer":
        with np.load(root/"HX"/"train.npz", allow_pickle=False) as source:
            x, q, y, g = (source[k] for k in ("x", "q", "y", "group"))
        if len(set(g)) != len(g) or center(q).any():
            raise ValueError("invalid training annulus")
        train = dict(panel(x, q), y=y)
        sd = y.std((0, 1), dtype=float).clip(1.e-7)
        for i, seed in enumerate(OUTER):
            for label in LAYOUTS[phase]:
                s, z, y0, ids = outer(train, seed, int(label[4:]))
                yield seed, label, i % 2, None, s, z, y0, sd, g[ids]
    if phase == "center":
        train, z, y, sd, g = load(root, "HX")
        for i, seed in enumerate(SEEDS):
            for label in LAYOUTS[phase]:
                yield seed, label, i % 2, None, reference(train, seed, label), z, y, sd, g
    if phase == "challenge":
        train, query, y, sd, g, first = dataset(root, "HX")
        if set(g) & set(first):
            raise ValueError("object overlap between panels")
        for i, seed in enumerate(HARD):
            axis, upper = i % 2, (i//2) % 2
            s, z, take = half(train, query, seed, axis, upper, "fixed")
            yield seed, "half", axis, upper, s, z, y[:, take], sd, g


def fingerprint(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def run(root, out, phases):
    out.mkdir(parents=True, exist_ok=False)
    files = paths(root, "HX") if set(phases) != {"outer"} else paths(root, "HX")[:1]
    plan = dict(pins=pins(), hashes=[digest(f) for f in files], phases=phases,
                layouts=LAYOUTS, arms=ARMS, primary=PRIMARY, seeds=dict(
                    outer=OUTER, center=SEEDS, challenge=HARD), cap_seconds=60,
                task="HX", references=16, sensors=0, atoms=60, simplex_steps=320,
                metrics="train-standardized RMSE per object, equal object mean",
                status="exploratory, reused historical development objects, no formal test",
                pressure_dictionary=hx_deficit.SPECS)
    (out/"plan.json").write_text(json.dumps(plan, indent=2))
    with (out/"rows.jsonl").open("x") as f:
        for phase in phases:
            for seed, label, axis, upper, s, z, y, sd, g in scenarios(root, phase):
                if center(s["q"]).any() or (phase != "outer" and not center(z["q"]).all()):
                    raise ValueError("invalid mask")
                if set(map(tuple, s["q"].reshape(-1, 2))) & set(map(tuple, z["q"][0])):
                    raise ValueError("held geometry seen in support")
                started = perf_counter()
                meta = dict(phase=phase, seed=seed, layout=label, axis=axis, upper=upper,
                            labels=s["y"].shape[1], queries=z["q"].shape[1],
                            order=fingerprint(np.sort(g)), inputs=fingerprint(
                                s["x"], s["q"], s["y"], z["x"], z["q"]))
                scores = {}
                for arm in ARMS:
                    seconds = 0.
                    preds = []
                    for i in range(0, len(g), 16):
                        sub = {k: v[i:i+16] for k, v in z.items()}
                        pred, elapsed, diag = fit(s, sub, axis, arm)
                        preds.append(pred)
                        seconds += elapsed
                    pred = np.concatenate(preds)
                    if (not 0 < seconds <= 60 or pred.shape != y.shape or
                            not np.isfinite(pred).all()):
                        raise ValueError(f"budget, shape or finiteness error in {arm}")
                    scores[arm], groups = error(pred, y, z["w"], sd, g)
                    channels = np.sqrt(np.square((pred-y)/sd).mean(1)).mean(0)
                    bias = ((pred-y)/sd).mean((0, 1))
                    r = dict(**meta, arm=arm, seconds=seconds, rmse=scores[arm], groups=groups,
                             channels=channels.tolist(), bias=bias.tolist(), diag=diag)
                    f.write(json.dumps(r, allow_nan=False)+"\n")
                f.flush()
                print(phase, seed, label, round(perf_counter()-started, 2),
                      *(round(x, 4) for x in scores.values()), flush=True)
    if pins() != plan["pins"] or [digest(f) for f in files] != plan["hashes"]:
        raise ValueError("source or inputs changed")
    (out/"complete").write_text("ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phases", nargs="+", choices=tuple(LAYOUTS), default=tuple(LAYOUTS))
    args = p.parse_args()
    run(args.root, args.out, args.phases)
