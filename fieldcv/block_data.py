"""Paired sensing designs outside an entirely unobserved spatial block.

Within a seed, task, width and reference count, both designs use identical
reference objects, per-object label counts and validation rows. A quarter
block abuts the centre so that tasks with inset query meshes have observations
in the evaluation region. Lake uses the original deep half at both widths.
"""
import numpy as np
from scipy.spatial import cKDTree

from .data import load
from .spatial_data import _compact, _partition


def _block(task, seed, width, s, z):
    keep, score, geom = _partition(task, "block", seed, s, z)
    actual = .5 if task == "Lake" else width
    lower = .5 if geom["upper"] else .5 - actual
    upper = .5 + actual if geom["upper"] else .5
    if actual != .5:
        def inside(d):
            u = d["q"][..., geom["axis"]]
            return (lower <= u) & (u < upper)
        keep, score = ~inside(s), inside(z)
    geom.update(lower=lower, upper_bound=upper, include_upper=upper == 1.,
                width=actual, requested_width=width)
    return keep & (s["w"] > 0), score & (z["w"] > 0), geom


def _spatial_order(q):
    """Morton order on a unit square. Continuous coordinates break cell ties."""
    bins = np.clip(np.floor(q * 65536.), 0, 65535).astype(np.uint64)
    key = np.zeros(len(q), dtype=np.uint64)
    for bit in range(16):
        for axis in (0, 1):
            key |= ((bins[:, axis] >> bit) & 1) << (2 * bit + axis)
    return np.lexsort((q[:, 1], q[:, 0], key))


def _sample(s, keep, seed, design):
    # One common phase for fixed. For complement the two phases alternate
    # across the randomized reference order from data.load. The same number
    # of labels is retained even for odd site counts (one shared endpoint).
    rng = np.random.default_rng([int(seed), 314159])
    phase = int(rng.integers(2))
    offset = float(rng.random())
    chosen = np.zeros_like(keep)
    refids = np.flatnonzero(keep.any(1))
    switched = 0
    for j, i in enumerate(refids):
        eligible = np.flatnonzero(keep[i])
        ids = eligible[_spatial_order(s["q"][i, eligible])]
        ids = np.roll(ids, int(offset * len(ids)))
        flip = int(design == "complement" and j % 2 == 1)
        bit = phase ^ flip
        chosen[i, ids[bit::2]] = True
        if len(ids) % 2:
            chosen[i, ids[-1]] = True
        switched += int(flip and len(ids) > 1)
    if not np.array_equal(chosen.sum(1), (keep.sum(1)+1)//2):
        raise ValueError("incorrect sampling budget")
    return chosen, dict(phase=phase, offset=offset, switched=switched)


def load_block(task, root, po_root, seed, n, design="fixed", width=.5):
    """Return s, z, y, sd, g, meta under a common region and label budget.

    The validation mask excludes any query closer than 1e-6 to *any*
    eligible support position before thinning either design. All fields
    use data.load conventions. The reporting denominator sd is metric-only.
    For nonaligned meshes, fixed means a shared spatial sampling rule, not
    identical physical points. A single available point is always retained.
    """
    if design not in ("fixed", "complement") or width not in (.25, .5) or n < 1:
        raise ValueError("invalid block design, width or count")
    s, z, y, sd, g = load(task, root, po_root, seed, n)
    eligible, score, geom = _block(task, seed, float(width), s, z)
    if not eligible.any():
        raise ValueError("no outside-block support")
    if task in ("HX", "LDC") and not ((s["q"] == s["q"][0]).all() and
                                        (eligible == eligible[0]).all()):
        raise ValueError("aligned reference sites required")
    pool = s["q"][eligible]
    safe = cKDTree(pool).query(z["q"][score], workers=1)[0] > 1.e-6
    score[score] = safe
    selected, info = _sample(s, eligible, seed, design)
    support, refs = _compact(s, selected)
    query, objects = _compact(dict(z, y=y), score)
    truth = query.pop("y")
    observed = s["q"][selected]
    gaps = cKDTree(observed).query(z["q"][score], workers=1)[0]
    counts = selected.sum(1)[refs]
    geom.update(info)
    meta = dict(task=task, layout="block", design=design, seed=int(seed),
                width=geom["width"], requested_width=float(width), geometry=geom,
                requested=int(n), n=len(refs), dropped_references=int(n-len(refs)),
                eligible_points=len(pool), eligible_unique=len(np.unique(pool, axis=0)),
                support_points=len(observed), support_unique=len(np.unique(observed, axis=0)),
                min_sites=int(counts.min()), max_sites=int(counts.max()),
                sites_per_reference=counts.tolist(),
                single_option=int((eligible.sum(1)==1).sum()),
                validation_total=len(g), validation_objects=len(objects),
                validation_groups=len(np.unique(g[objects])),
                validation_points=int(score.sum()), boundary_duplicates=int((~safe).sum()),
                gap_min=float(gaps.min()), gap_median=float(np.median(gaps)),
                gap_max=float(gaps.max()))
    return support, query, truth, sd, g[objects], meta
