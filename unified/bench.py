"""Single-thread, interleaved wall-clock audit on 32 synthetic val objects.

Run from research423 with
python -B -m unified.bench --cache CACHE --out bench.json --local-kernel

Only the four training packets are read. Input raster generation is common
and excluded. Each timed method starts from the same 32 raw coefficient
rasters and ends with its 32 prediction arrays, including any context work.
The 36-grid solver supplies the validation reference after its timed pass.
"""
from __future__ import annotations

import os
_THREAD_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
if __name__ == "__main__":
    for key in _THREAD_KEYS:
        os.environ[key] = "1"
    os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from . import fields, panels, third, transport


SIZE = 32
SEED = 310913
FIT_SEED = 19
SOURCES = (*fields.TASKS, panels.PUBLIC)
DIRECT = {"Grid22": 22, "Grid24": 24, "Grid36": 36}
STEPS = {"Step2": 2, "Step3": 3, "Step4": 4}


def _digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def _fit(cache, arms):
    parts, sources, fitting = [], {}, {}
    for task in SOURCES:
        start = time.perf_counter()
        part = panels.read(cache, task, "train")
        elapsed = time.perf_counter()-start
        if ("y" not in part or "context" not in part or part["f"].shape[-1] != 6
                or part["y"].shape != part["f"].shape[:-1]
                or not np.isfinite(part["y"]).all()
                or len(np.unique(part["group"])) != len(part["q"])):
            raise ValueError("missing or invalid training packet for "+task)
        sources[task] = dict(objects=len(part["q"]), read_seconds=elapsed,
                             sha256=panels.panel(cache, task, "train"))
        parts.append(part)
    states = {}
    for arm in arms:
        start = time.perf_counter()
        states[arm] = transport.train(parts, arm, FIT_SEED)
        fitting[arm] = time.perf_counter()-start
    return states, sources, fitting


def _batch(name, batch, idx, states):
    start = time.perf_counter()
    extra = {}
    if name in states:
        f, context = panels._flux_context(batch, idx)
        packet = dict(f=f, context=context, q=batch["q"], w=batch["w"])
        middle = time.perf_counter()
        pred = transport.predict(states[name], packet)
        end = time.perf_counter()
        extra = dict(prior_context_seconds=middle-start, predict_seconds=end-middle)
    elif name in STEPS:
        pred = np.stack([third.third(x, q, steps=STEPS[name])
                         for x, q in zip(batch["x"], batch["q"])])
        end = time.perf_counter()
    elif name == "Grid36":
        pred = np.stack([fields._solve(x, fields.GRID)[1:-1, 1:-1, 0]
                         .reshape(-1, 1)[j] for x, j in zip(batch["x"], idx)]).astype("f4")
        end = time.perf_counter()
    else:
        pred = np.stack([fields._sample(fields._solve(x, DIRECT[name]), q)[:, :1]
                         for x, q in zip(batch["x"], batch["q"])]).astype("f4")
        end = time.perf_counter()
    if pred.shape != (*batch["q"].shape[:2], 1) or not np.isfinite(pred).all():
        raise ValueError("invalid predictions from "+name)
    return pred, dict(seconds=end-start, **extra)


def _run_task(task, states, repeats, rng):
    tick = time.perf_counter()
    batch, idx = fields._observations(task, "val", SEED, SIZE)
    input_seconds = time.perf_counter()-tick
    if "y" in batch or len(batch["x"]) != SIZE or fields.GRID != DIRECT["Grid36"]:
        raise ValueError("unexpected benchmark input")
    names = (*states, *STEPS, *DIRECT)
    # Warm every path on the identical batch. Retain these timings separately.
    # Predictors receive no labels, precalculated features or solved fields.
    warmup, predictions = {}, {}
    for name in rng.permutation(names).tolist():
        predictions[name], warmup[name] = _batch(name, batch, idx, states)
    details = []
    for r in range(repeats):
        # Reverse successive random permutations to balance first/last effects.
        order = rng.permutation(names).tolist() if r % 2 == 0 else order[::-1]
        for pos, name in enumerate(order):
            pred, measurement = _batch(name, batch, idx, states)
            if not np.array_equal(pred, predictions[name]):
                raise ArithmeticError("prediction drift across repeats for "+name)
            details.append(dict(repeat=r, position=pos, arm=name, **measurement))

    reference = predictions["Grid36"].astype(float)
    estimates = {}
    for name in names:
        values = [d for d in details if d["arm"] == name]
        sec = np.array([d["seconds"] for d in values])
        rmse = np.sqrt(np.mean((predictions[name]-reference)**2, axis=(1, 2)))
        estimates[name] = dict(median_seconds=float(np.median(sec)),
                               mean_seconds=float(sec.mean()),
                               median_ms_per_object=float(np.median(sec)*1000./SIZE),
                               min_seconds=float(sec.min()), max_seconds=float(sec.max()),
                               q25_seconds=float(np.quantile(sec, .25)),
                               q75_seconds=float(np.quantile(sec, .75)),
                               mean_object_rmse=float(rmse.mean()),
                               object_rmse=rmse.tolist(), sha256=_digest(predictions[name]))
        if name in states:
            for key in ("prior_context_seconds", "predict_seconds"):
                estimates[name]["median_"+key] = float(np.median([d[key] for d in values]))
    print(task, {k: round(v["median_ms_per_object"], 4) for k, v in estimates.items()},
          flush=True)
    return dict(groups=batch["group"].tolist(), points=batch["q"].shape[1],
                input_sha256=_digest(batch["x"]), query_sha256=_digest(batch["q"]),
                input_seconds=input_seconds, warmup=warmup,
                summary=estimates, measurements=details)


def run(cache, out, repeats=6, local_kernel=False):
    cache, out = Path(cache), Path(out)
    if repeats < 2 or repeats % 2:
        raise ValueError("use an even repeat count of at least two")
    if out.exists():
        raise FileExistsError(out)
    if any(os.environ.get(key) != "1" for key in _THREAD_KEYS):
        raise RuntimeError("run as python -B -m unified.bench for single-thread timing")
    models = ("Transport", "LocalKernel") if local_kernel else ("Transport",)
    states, sources, fitting = _fit(cache, models)
    report = dict(batch=SIZE, split="val", seed=SEED, fit_seed=FIT_SEED,
                  repeats=repeats, pooled_sources=sources, fit_seconds=fitting,
                  timing="perf_counter, seconds per batch, warmups excluded",
                  scope="raw raster and query to predictions, input generation and fit separate",
                  reference="Grid36 is the validation discretization, not a learned prediction",
                  versions=dict(python=platform.python_version(), numpy=np.__version__,
                                scipy=scipy.__version__, platform=platform.platform()),
                  thread_env={k: os.environ.get(k) for k in (*_THREAD_KEYS, "MKL_THREADING_LAYER")},
                  code={name: hashlib.sha256(Path(__file__).with_name(name+".py").read_bytes()).hexdigest()
                        for name in ("bench", "fields", "panels", "defect", "third",
                                     "context", "transport", "loggain")},
                  tasks={})
    rng = np.random.default_rng(SEED)
    for task in fields.TASKS:
        report["tasks"][task] = _run_task(task, states, repeats, rng)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    with out.open("x", encoding="utf8") as stream:
        stream.write(payload+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=6, help="even count, excluding warmup")
    parser.add_argument("--local-kernel", action="store_true", help="include pooled LocalKernel")
    args = parser.parse_args()
    run(args.cache, args.out, args.repeats, args.local_kernel)
