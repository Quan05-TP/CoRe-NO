"""Development-only few-shot panels with a shared, same-object anchor budget."""
import numpy as np
from scipy.spatial import cKDTree

from . import block_data


def _anchor_indices(q, valid, inside, score, geom, k):
    """Select by perpendicular distance to the slab. Break ties lexicographically."""
    axis = geom["axis"]
    u = q[..., axis]
    dist = np.maximum(geom["lower"] - u, u - geom["upper_bound"])
    allowed = valid & ~inside
    # Roundoff across a boundary must not expose a scored location as an anchor.
    close = allowed & (dist <= 1.e-6)
    for i in np.flatnonzero(close.any(1) & score.any(1)):
        gap = cKDTree(q[i, score[i]]).query(q[i, close[i]], workers=1)[0]
        allowed[i, close[i]] = gap > 1.e-6
    order = np.lexsort((q[..., 1], q[..., 0], np.where(allowed, dist, np.inf)))
    return allowed.sum(1) >= k, order[:, :k]


def panel(task, root, po_root, seed, n, design="fixed", width=.5, k=1):
    """Keep load_block scores for objects with at least k outside-block labels.

    Returns None when no scored object has k eligible anchors. In that case
    load_block on the same arguments provides the entire excluded denominator.
    The reference bank and scoring weights are unchanged. The query contains
    aq and ay for every method, never the withheld field.
    """
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    s, z, y, sd, g, meta = block_data.load_block(
        task, root, po_root, seed, n, design, width)
    # Recover raw row indices, not group IDs. Several profiles may share a
    # weather cell. The cached loader returns isolated copies on each call.
    ref, raw, labels, _, groups = block_data.load(task, root, po_root, seed, n)
    eligible, inside, geom = block_data._block(task, seed, float(width), ref, raw)
    score = inside.copy()
    if meta["boundary_duplicates"]:
        gap = cKDTree(ref["q"][eligible]).query(raw["q"][inside], workers=1)[0]
        score[inside] = gap > 1.e-6
    rows = np.flatnonzero(score.any(1))
    if not (np.array_equal(groups[rows], g) and
            np.array_equal(raw["q"][score], z["q"][z["w"] > 0])):
        raise ValueError("validation row alignment differs from load_block")
    enough, indices = _anchor_indices(raw["q"], raw["w"] > 0, inside, score, geom, k)
    keep = enough[rows]
    if not keep.any():
        return None
    rows = rows[keep]
    z = {name: arr[keep] for name, arr in z.items()}
    pick = (rows[:, None], indices[rows])
    z.update(aq=raw["q"][pick], ay=labels[pick])
    g = g[keep]
    gaps = cKDTree(s["q"][s["w"] > 0]).query(z["q"][z["w"] > 0], workers=1)[0]
    meta.update(anchor_k=int(k), anchor_points=int(k * len(g)),
                anchor_rule="nearest_block_boundary",
                pre_anchor_objects=meta["validation_objects"],
                pre_anchor_points=meta["validation_points"],
                pre_anchor_groups=meta["validation_groups"],
                dropped_no_anchor=int((~keep).sum()),
                validation_objects=len(g), validation_groups=len(np.unique(g)),
                validation_points=int(len(gaps)), gap_min=float(gaps.min()),
                gap_median=float(np.median(gaps)), gap_max=float(gaps.max()))
    return s, z, y[keep], sd, g, meta
