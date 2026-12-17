"""In-memory development splits for field reconstruction, in physical units."""
from functools import lru_cache
from pathlib import Path

import numpy as np


_TASKS = {"AR", "HX", "LDC", "Lake", "PO"}


def _split(folder, part):
    if part not in ("train", "val"):
        raise ValueError("only development splits are allowed")
    rows, groups, entities = [], [], []
    for path in sorted((folder / part).glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            rows.append({key: np.asarray(data[key], dtype=np.float32)
                         for key in ("x", "q", "y", "w", "sx", "sy")})
            groups.append(str(data["group"].item()))
            entities.append(str(data["entity"].item()) if "entity" in data else None)
    if not rows:
        raise FileNotFoundError(f"empty split {folder / part}")
    if None in entities and (folder.name == "Lake" or any(e is not None for e in entities)):
        raise ValueError("missing entity identifiers")

    n = len(rows)
    nx = max(len(row["x"]) for row in rows)
    nq = max(len(row["q"]) for row in rows)
    nc = rows[0]["y"].shape[1]
    arrays = dict(x=np.zeros((n,nx,8), np.float32), xm=np.zeros((n,nx), bool),
                  q=np.zeros((n,nq,2), np.float32), w=np.zeros((n,nq), np.float64),
                  y=np.zeros((n,nq,nc), np.float32),
                  sx=np.stack([r["sx"] for r in rows]),
                  sy=np.stack([r["sy"] for r in rows]))
    if (arrays["sx"].shape[-1] != 2 or arrays["sy"].ndim != 3 or
            arrays["sx"].shape[:2] != arrays["sy"].shape[:2]):
        raise ValueError("invalid external sensor layout")
    for i, row in enumerate(rows):
        m, k = len(row["x"]), len(row["q"])
        w = row["w"].astype(np.float64)
        if (not m or not k or row["x"].shape != (m,8) or row["q"].shape != (k,2)
                or row["y"].shape != (k,nc) or w.shape != (k,)
                or np.any(w < 0) or not w.sum() > 0):
            raise ValueError(f"invalid field layout in {folder.name} {part} row {i}")
        arrays["x"][i,:m] = row["x"]
        arrays["xm"][i,:m] = True
        arrays["q"][i,:k] = row["q"]
        arrays["y"][i,:k] = row["y"]
        arrays["w"][i,:k] = w / w.sum()
    if not all(np.isfinite(arr).all() for arr in arrays.values()):
        raise ValueError(f"nonfinite data in {folder.name} {part}")
    return arrays, np.asarray(groups, dtype=str), entities


@lru_cache(maxsize=len(_TASKS))
def _cached(folder):
    train, tg, te = _split(folder, "train")
    query, vg, ve = _split(folder, "val")
    if set(tg).intersection(vg) or (set(te).intersection(ve) - {None}):
        raise ValueError(f"train/val group or entity overlap in {folder.name}")
    # This global scale belongs only to the metric. The model receives raw
    # values and must estimate any normalization from its own reference rows.
    observed = train["y"][train["w"] > 0]
    scale = np.maximum(observed.std(axis=0, dtype=np.float64), 1.e-7)
    truth = query.pop("y")
    if truth.shape[-1] != len(scale):
        raise ValueError("channel mismatch")
    return train, tg, te, query, truth, scale, vg


def load(task, root, po_root, seed, count):
    """Return references, query inputs, validation truth, metric scale and groups.

    The reference order depends only on seed. The same permutation is scanned
    for every budget, keeping at most one row per group and per entity.
    The caller controls which of the raw sensor readings are visible.
    """
    if task not in _TASKS or not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("unknown task or invalid reference budget")
    folder = (Path(po_root if task == "PO" else root) / task).resolve()
    train, tg, te, query, truth, scale, vg = _cached(folder)
    chosen, used_groups, used_entities = [], set(), set()
    for i in np.random.default_rng(seed).permutation(len(tg)):
        if len(chosen) == count:
            break
        if tg[i] in used_groups or (te[i] is not None and te[i] in used_entities):
            continue
        chosen.append(i)
        used_groups.add(tg[i])
        used_entities.add(te[i])
    if len(chosen) != count:
        raise ValueError(f"{task} has only {len(chosen)} disjoint references for seed {seed}")
    idx = np.asarray(chosen, dtype=np.intp)
    # Fancy indexing and copies isolate in-place masking from the cached data.
    return ({k: v[idx] for k,v in train.items()}, {k: v.copy() for k,v in query.items()},
            truth.copy(), scale.copy(), vg.copy())
