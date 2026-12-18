"""Build normalized legacy development panels with prediction-only neighbors.

    python -m unified.old_context --cache OLD --out NEW

Scale without centering to preserve physical zeros and the sign convention
of the shared model. Training quadrature is normalized separately per object.
All training packets are finalized before opening any validation packet.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ in ("__main__", "__mp_main__"):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np

from . import context, panels


def _sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _moments(y, w):
    wt = w.astype("f8")
    wt /= wt.sum(1, keepdims=True)
    field = y.astype("f8")
    mu = np.einsum("nq,nqc->c", wt, field) / len(y)
    sd = np.sqrt(np.einsum("nq,nqc->c", wt, (field-mu)**2) / len(y))
    return dict(mean=mu.tolist(), std=sd.tolist(), scale=sd.clip(1.e-7).tolist())


def _neighbors(q, f, mask):
    """Only active positions and predicted fields enter the neighborhood."""
    result = np.zeros((*f.shape[:-1], 8), "f4")
    for i, valid in enumerate(mask):
        xy = q[i, valid]
        if len(xy) < 2 or np.ptp(xy, axis=0).max() < 7.e-8:
            continue
        for c in range(f.shape[2]):
            z = f[i, valid, c]
            result[i, valid, c] = context.extend(z, xy, xy, z)
    return result


def _convert(cache, stage, task, split, fitted):
    if (split, fitted is None) not in (("train", True), ("val", False)):
        raise ValueError("expected a training fit or frozen validation transform")
    src = cache / f"{task}.{split}.npz"
    if not src.is_file() or src.is_symlink():
        raise ValueError("missing or linked input " + src.name)
    source = _sha(src)
    with np.load(src, allow_pickle=False) as z:
        if "context" in z.files:
            raise ValueError("expected original legacy packet")
        q, f, w, group, y = (z[k] for k in ("q", "f", "w", "group", "y"))
    if (_sha(src) != source or w.ndim != 2 or not len(w) or q.shape != (*w.shape, 2)
            or y.ndim != 3 or y.shape[:2] != w.shape or f.shape != (*y.shape, 6)
            or not np.isfinite(w).all() or (w < 0).any() or (w.sum(1) <= 0).any()
            or group.shape != (len(w),) or group.dtype.kind != "U"
            or len(set(group)) != len(group)):
        raise ValueError("invalid or changed packet " + src.name)
    mask = w > 0
    for a in (q, f, y):
        a[~mask] = 0.
        if not np.isfinite(a).all():
            raise ValueError("nonfinite active point in " + src.name)
    if fitted is None:
        fitted = _moments(y, w)
    scale = np.array(fitted["scale"])
    if scale.shape != (y.shape[-1],):
        raise ValueError("inconsistent channels " + task)
    values = (f/scale[:, None]).astype("f4")
    labels = (y/scale).astype("f4")
    if not np.isfinite(labels).all():
        raise ValueError("label overflow " + task)
    extra = _neighbors(q, values, mask)
    dst = stage / src.name
    panels.save(dst, dict(q=q, f=values, y=labels, w=w, group=group, context=extra))
    record = dict(input_sha256=source, output_sha256=_sha(dst), shape=list(extra.shape),
                  active_points=int(mask.sum()), objects=len(w))
    return fitted, group.tolist(), record


def prepare(cache, out, workers=3):
    cache, out = Path(cache), Path(out)
    if workers < 1 or out.resolve() == cache.resolve():
        raise ValueError("expected distinct cache and output, and positive workers")
    out.mkdir(parents=True, exist_ok=True)
    files = [f"{t}.{s}.npz" for t in panels.OLD for s in ("train", "val")]
    if any((out / p).exists() or (out / p).is_symlink() for p in [*files, "old_context.json"]):
        raise FileExistsError("legacy output already exists")
    meta = dict(transform="divide_by_train_std", floor=1.e-7, centered=False,
                geometry="active queries only", train_weighting="equal objects, quadrature within",
                code={p.name: _sha(p) for p in (Path(__file__), Path(context.__file__))},
                systems={t: {} for t in panels.OLD})
    fit, known = {}, {}
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        with ProcessPoolExecutor(max_workers=min(workers, len(panels.OLD))) as pool:
            for split in ("train", "val"):
                futures = {t: pool.submit(_convert, cache, stage, t, split, fit.get(t))
                           for t in panels.OLD}
                for task, job in futures.items():
                    moments, groups, row = job.result()
                    info = meta["systems"][task]
                    if split == "train":
                        known[task] = set(groups)
                        info["training"] = fit[task] = moments
                    elif known[task].intersection(groups):
                        raise ValueError("training and development groups overlap " + task)
                    info[split] = row
                    print(task, split, row["shape"], flush=True)
        (stage / "old_context.json").write_text(
            json.dumps(meta, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf8")
        for name in [*files, "old_context.json"]:
            (stage / name).rename(out / name)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    prepare(**vars(parser.parse_args()))
