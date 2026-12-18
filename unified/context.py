"""Label-free spatial neighborhoods of a six-predictor scalar panel.

For D = f0 - f1 and H = f5 - f2, columns 0:4 are the means of D and H
on the nearest four points and then a wider radial Gaussian neighborhood.
Columns 4:8 are uncentered RMS values in the same order. The first scale
is a four-point box average (the axial cross on an interior square grid).
The second has sigma = 2h, cutoff = 3 sigma, where h is the nearest
noncoincident distance to that query. Geometry is cached without values.
"""
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix


@lru_cache(maxsize=8)
def _cloud(raw):
    points = np.frombuffer(raw, dtype=np.float64).reshape(-1, 2)
    # Canonical point order makes distance ties independent of source order.
    nodes, inv, count = np.unique(points, axis=0, return_inverse=True, return_counts=True)
    return cKDTree(nodes), inv.ravel(), count


@lru_cache(maxsize=16)
def _weights(raw, targets):
    tree, _, _ = _cloud(raw)
    q = np.frombuffer(targets, dtype=np.float64).reshape(-1, 2)
    m = len(tree.data)
    d, _ = tree.query(q, k=min(5, m), workers=1)
    d = d.reshape(len(q), -1)
    # Coordinates are in unit-box units. A repeated query, including its
    # float32 roundoff copy, must never contribute as its own neighbor.
    eps = 1.e-7
    valid = d > eps
    if not valid.any(axis=1).all():
        raise ValueError("no distinct neighbor")
    h = np.min(np.where(valid, d, np.inf), axis=1)
    reach = np.maximum(6.*h, d[:, -1])*(1.+1.e-12)
    candidates = tree.query_ball_point(q, reach, workers=1)
    lengths = np.array([len(group) for group in candidates])
    row = np.repeat(np.arange(len(q)), lengths)
    col = np.concatenate(candidates).astype(np.intp)
    distance = np.linalg.norm(q[row]-tree.data[col], axis=1)
    take = distance > eps
    row, col, distance = row[take], col[take], distance[take]
    # Resolve equal-radius ties by lexicographic canonical coordinate index.
    order = np.lexsort((col, distance, row))
    row, col, distance = row[order], col[order], distance[order]
    counts = np.bincount(row, minlength=len(q))
    if not counts.all():
        raise ValueError("no distinct neighbor")
    rank = np.arange(len(row))-np.repeat(np.cumsum(counts)-counts, counts)
    near = rank < 4
    local = csr_matrix((1./np.minimum(4, counts[row[near]]), (row[near], col[near])),
                       shape=(len(q), m))
    wide = distance <= 6.*h[row]*(1.+1.e-12)
    i, j = row[wide], col[wide]
    a = np.exp(-.5*(distance[wide]/(2.*h[i]))**2)
    a /= np.bincount(i, weights=a, minlength=len(q))[i]
    return local, csr_matrix((a, (i, j)), shape=(len(q), m))


def extend(full_f, full_q, q, f):
    """Return [Q,8] float32, recomputing responses on every call.

    Coordinates are normalized. Duplicate cloud locations are averaged
    before computing moments. At most four distinct neighbors are used on
    tiny clouds. The query may also be absent from the full cloud. Its
    six values determine the required shape but never enter a local mean.
    """
    xy, target, bank, query = [np.asarray(t, dtype=np.float64)
                               for t in (full_q, q, full_f, f)]
    if (xy.ndim != 2 or xy.shape[1] != 2 or not len(xy)
            or target.ndim != 2 or target.shape[1] != 2
            or bank.shape != (len(xy), 6) or query.shape != (len(target), 6)
            or not all(np.isfinite(t).all() for t in (xy, target, bank, query))):
        raise ValueError("expected finite coordinates and six prediction columns")
    if not len(target):
        return np.empty((0, 8), dtype=np.float32)
    raw = xy.tobytes()
    _, inv, count = _cloud(raw)
    diff = bank[:, [0, 5]]-bank[:, [1, 2]]
    if len(count) == len(bank):
        values = np.empty_like(diff)
        values[inv] = diff
    else:
        values = np.zeros((len(count), 2))
        np.add.at(values, inv, diff)
        values /= count[:, None]
    moments = np.column_stack((values, values*values))
    local, wide = _weights(raw, target.tobytes())
    a, b = local@moments, wide@moments
    return np.column_stack((a[:, :2], b[:, :2], np.sqrt(a[:, 2:]),
                            np.sqrt(b[:, 2:]))).astype(np.float32)
