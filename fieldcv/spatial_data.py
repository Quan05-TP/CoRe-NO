"""Development-only spatial holdouts shared across all reference objects.

No field values enter the geometry rule. Support draws use data.load and
remain nested across count budgets. Metrics alone may see the train scale.
"""
import numpy as np
from scipy.spatial import cKDTree

from .data import load


def _partition(task, layout, seed, s, z):
    rng = np.random.default_rng([int(seed), 271828])
    q, u = s["q"], z["q"]
    if layout not in ("block", "scatter"):
        raise ValueError("expected scatter or block")
    if layout == "block":
        # A fixed deep interval prevents training on deeper observations
        # when the query is an extrapolation from shallower lake depths.
        axis, upper = (1, True) if task == "Lake" else (
            int(rng.integers(2)), bool(rng.integers(2)))
        def held(a):
            return (a[..., axis] >= .5) == upper
        return ~held(q), held(u), dict(axis=axis, upper=upper, threshold=.5)

    if task in ("HX", "LDC"):
        loc = q[0]
        if not (q == loc).all() or not (s["w"] > 0).all():
            raise ValueError("expected aligned reference sites")
        quadrant = (loc[:, 0] >= .5).astype(int) + 2 * (loc[:, 1] >= .5)
        ids = []
        for region in np.unique(quadrant):
            idx = rng.permutation(np.flatnonzero(quadrant == region))
            ids.extend(idx[:max(1, round(len(idx) / 3))])
        idx = np.asarray(ids)
        def held(a):
            return (a[..., None, :] == loc[idx]).all(-1).any(-1)
        return ~held(q), held(u), dict(aligned=True, held_indices=sorted(map(int, ids)))

    if task == "Lake":
        # One of each three depth bands is reserved throughout the bank.
        ids = np.arange(0, 12, 3) + rng.integers(3, size=4)
        def held(a):
            return np.isin(np.clip(np.floor(a[..., 1] * 12), 0, 11), ids)
        return ~held(q), held(u), dict(depth_bands=12, held_bands=ids.tolist())

    # Every quadrant of the unit square contains a random 3x3 permutation
    # pattern. A scoring cell has no observed reference points, even on
    # objects whose meshes are different from the query mesh.
    cells = np.zeros((6, 6), dtype=bool)
    for i in (0, 3):
        for j in (0, 3):
            cells[i + np.arange(3), j + rng.permutation(3)] = True
    def held(a):
        ij = np.clip(np.floor(a * 6).astype(int), 0, 5)
        return cells[ij[..., 0], ij[..., 1]]
    return ~held(q), held(u), dict(grid=6, held_cells=np.argwhere(cells).tolist())


def _compact(data, mask):
    """Remove positions and field values physically, including dropped rows."""
    rows = np.flatnonzero(mask.any(1))
    if not len(rows):
        raise ValueError("empty spatial panel")
    n, k = len(rows), int(mask.sum(1).max())
    a, b = np.nonzero(mask)
    dest = np.searchsorted(rows, a)
    slots = mask.cumsum(1)[a, b] - 1
    result = {}
    for key, v in data.items():
        if key in ("q", "w", "y"):
            out = np.zeros((n, k) + v.shape[2:], dtype=v.dtype)
            out[dest, slots] = v[a, b]
            result[key] = out
        else:
            result[key] = v[rows]
    result["w"] /= result["w"].sum(1, keepdims=True)
    return result, rows


def load_space(task, root, po_root, seed, n, layout):
    """Return support, query, held-out field, metric scale, groups and metadata.

    The last two site axes use the same convention as data.load. A point
    with w==0 is padding, has zero coordinates and must never enter a fit.
    A reference without retained positions or a validation object without
    scoring positions is removed. Metadata records both denominators.
    Sensor values are untouched. Callers must apply their observation panel.
    """
    if n < 1:
        raise ValueError("at least one reference is required")
    s, z, y, sd, g = load(task, root, po_root, seed, n)
    keep, test, params = _partition(task, layout, seed, s, z)
    keep &= s["w"] > 0
    test &= z["w"] > 0
    if not keep.any():
        raise ValueError("no observed sites")
    # Prevent accidental near-duplicates, e.g. round-off at a cell edge.
    observed = s["q"][keep]
    distances = cKDTree(observed).query(z["q"][test], k=1, workers=1)[0]
    valid = distances > 1.e-6
    test[test] = valid
    distances = distances[valid]
    support, refids = _compact(s, keep)
    query, vids = _compact(dict(z, y=y), test)
    truth = query.pop("y")
    counts = keep.sum(1)[refids]
    meta = dict(task=task, layout=layout, seed=int(seed), geometry=params,
                requested=int(n), n=len(refids), dropped_references=int(n-len(refids)),
                support_points=int(keep.sum()), min_sites=int(counts.min()),
                max_sites=int(counts.max()), validation_total=len(g),
                validation_objects=len(vids), validation_groups=len(np.unique(g[vids])),
                validation_points=int(test.sum()), boundary_duplicates=int((~valid).sum()),
                gap_min=float(distances.min()), gap_median=float(np.median(distances)),
                gap_max=float(distances.max()))
    return support, query, truth, sd, g[vids], meta
