"""Post-freeze scoring dependency. Importing this file performs no generation.

Call truth only after predictions are sealed. The caller must compare group,
q and w with the frozen forecast packet before using any labels. Control
timings cover independent solves and interpolation, excluding shared input
generation and reference-label computation.
"""
from time import perf_counter

import numpy as np

from . import fields


def _synthetic(task, split, seed, count):
    panel, selected = fields._observations(task, split, seed, count)
    q, x = panel["q"], panel["x"]
    # Match fields.generate exactly: pick nodes by integer indices, never
    # interpolate the high-resolution field at rounded float32 coordinates.
    fine = np.stack([fields._solve(tokens, fields.GRID)[1:-1, 1:-1, 0]
                     .reshape(-1, 1)[idx] for tokens, idx in zip(x, selected)]).astype("f4")
    finer, seconds = {}, {}
    for n in (22, 24):
        name = f"Grid{n}"
        start = perf_counter()
        finer[name] = np.stack([
            fields._sample(fields._solve(tokens, n), positions)[:, :1]
            for tokens, positions in zip(x, q)
        ]).astype("f4")
        seconds[name] = perf_counter()-start
    from .third import third
    for k in (3,4):
        start=perf_counter()
        finer[f"Step{k}"]=np.stack([third(t,q0,k) for t,q0 in zip(x,q)])
        seconds[f"Step{k}"]=perf_counter()-start
    return dict(y=fine, group=panel["group"], q=q, w=panel["w"], finer=finer, seconds=seconds)


def truth(task, seed, count, public=False):
    """Return the labeled scoring panel and independent finer-grid controls.

    SC dispatches by task name. public=True is an optional assertion that
    the caller requested that public benchmark rather than a simulation.
    """
    if task == "SC":
        from . import public_new
        panel = public_new.generate(task, "test", seed, count)
        result = {k: np.asarray(panel[k]) for k in ("y", "group", "q", "w")}
        result.update(finer={}, seconds={})
    elif not public and task in fields.ALL:
        result = _synthetic(task, "test", seed, count)
    else:
        raise ValueError("unsupported scoring task or inconsistent public flag")
    y, groups, q, w = (result[k] for k in ("y", "group", "q", "w"))
    if (q.ndim != 3 or q.shape[0] != count or q.shape[2] != 2 or
            w.shape != q.shape[:2] or groups.shape != (count,) or
            len(np.unique(groups)) != count or y.ndim != 3 or
            y.shape[:2] != w.shape or y.shape[-1] < 1 or
            (w < 0.).any() or not np.allclose(w.sum(axis=1), 1., atol=1.e-5) or
            any(not np.isfinite(a).all() for a in (q, w, y))):
        raise ValueError("invalid scoring panel")
    for name, prediction in result["finer"].items():
        if (prediction.shape != y.shape or not np.isfinite(prediction).all() or
                not 0. < result["seconds"][name] < np.inf):
            raise ValueError("invalid finer control")
    return result
