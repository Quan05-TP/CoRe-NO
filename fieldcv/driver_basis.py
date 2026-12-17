"""Target-free descriptors of drivers at arbitrarily located field queries.

Inputs follow the normalized coordinate convention of fieldcv.data. The first
two driver columns are positions, followed by at most six channels. Both
driver and sensor transforms are fitted on observed support inputs only.
No values of the reconstructed field enter these features.
"""
import numpy as np
from scipy.spatial.distance import cdist


def _inputs(d, sites):
    mask = np.asarray(d["xm"], bool)
    x = np.asarray(d["x"])
    if (x.ndim != 3 or x.shape[:2] != mask.shape or not 2 <= x.shape[2] <= 8
            or not mask.any(1).all()):
        raise ValueError("expected one or more valid drivers per object")
    x = np.where(mask[:, :, None], x, 0.).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite observed driver")
    x = np.pad(x, ((0, 0), (0, 0), (0, 8-x.shape[2])))
    panel = None
    if sites and "sy" in d and d["sy"].shape[1]:
        k = d["sy"].shape[1]
        if k < sites or k % sites:
            raise ValueError("invalid uniform observation budget")
        # Never read a value from an unrevealed station.
        positions = np.asarray(d["sx"][:, ::k//sites], dtype=np.float64)
        readings = np.asarray(d["sy"][:, ::k//sites], dtype=np.float64)
        if (not np.isfinite(positions).all() or not np.isfinite(readings).all()
                or positions.shape != (len(x), sites, 2) or readings.ndim != 3
                or readings.shape[:2] != (len(x), sites) or not readings.shape[2]):
            raise ValueError("invalid visible sensor panel")
        panel = positions, readings
    return x, mask, panel


def _stats(x):
    mean = x.mean(0)
    sd = x.std(0)
    # Constant columns cannot contribute standardized signal.
    return mean, np.where(sd > 1.e-7*(1.+abs(mean)), sd, np.inf)


def _describe(inputs, stats):
    x, mask, _ = inputs
    xy = x[..., :2]
    mu, scale = stats
    f = np.clip((x[..., 2:]-mu)/scale, -8., 8.)
    f *= mask[..., None]
    n = mask.sum(1, keepdims=True)
    mean = f.sum(1)/n
    residual = (f-mean[:, None])*mask[..., None]
    sd = np.sqrt(np.square(residual).sum(1)/n)
    # Functional descriptors work for sequences as well as sampled boundaries.
    probes = np.concatenate([np.cos(j*np.pi*xy) for j in (1, 2, 4)], axis=2)
    moments = (residual.transpose(0, 2, 1) @ probes)/n[..., None]
    desc = np.hstack((mean, sd, moments.reshape(len(f), 36)))
    return desc, residual


def _scores(a, b):
    mu, sd = _stats(a)
    A, B = [np.clip((v-mu)/sd, -8., 8.) for v in (a, b)]
    # Use the same train-fitted directions for every query location and object.
    _, values, rows = np.linalg.svd(A, full_matrices=False)
    rank = min(6, int(np.sum(values > 1.e-8*(1.+values[0]))))
    axes = rows[:rank].T.copy()
    axes *= np.sign(axes[np.abs(axes).argmax(0), np.arange(rank)])
    axes *= np.sqrt(len(A))/np.maximum(values[:rank], .05*np.sqrt(len(A)))
    axes = np.pad(axes, ((0, 0), (0, 6-rank)))
    return [np.clip(v @ axes, -6., 6.) for v in (A, B)]


def _interior_line(xy):
    # An axis indexing time may look like a row of boundary nodes. When
    # collinear *inside* the unit square, use the sequence through global
    # moments only. A line on a domain face keeps its spatial interpretation.
    constant = np.ptp(xy, axis=0) < 1.e-7
    return np.any(constant & (xy[0] > 1.e-6) & (xy[0] < 1.-1.e-6))


def _extend(points, query, values):
    """Two normalized inverse-distance kernels, not an exact PDE solver."""
    r2 = cdist(query, points, "sqeuclidean")
    broad = 1./(r2+.16**2)
    fine = 1./(r2+.025**2)
    fine *= np.sqrt(fine)
    geom = np.column_stack((np.sqrt(r2.min(1)), np.log(broad.mean(1))))
    low = (broad @ values)/broad.sum(1, keepdims=True)
    high = (fine @ values)/fine.sum(1, keepdims=True)
    return geom, low, high-low


def _at(d, inputs, residual, scores, panel_stats):
    x, mask, panel = inputs
    q = np.asarray(d["q"], dtype=np.float64)
    valid = np.asarray(d["w"]) > 0
    if (q.shape != valid.shape+(2,) or len(q) != len(x)
            or not np.isfinite(q[valid]).all()):
        raise ValueError("invalid query locations")
    q = np.where(valid[..., None], q, .5)
    out = np.zeros((*valid.shape, 40), dtype=np.float64)
    u, v = (2*q-1.).transpose(2, 0, 1)
    out[..., 0] = 1.
    out[..., 1:8] = np.stack((u, v, u*v, u*u, v*v, np.cos(np.pi*u),
                             np.cos(np.pi*v)), axis=-1)
    out[..., 10:16] = scores[:, None]
    out[..., 16:20] = scores[:, None, :4]*u[..., None]
    out[..., 20:24] = scores[:, None, :4]*v[..., None]
    if panel is not None:
        pos, raw = panel
        loc, scale = panel_stats
        r = np.clip((raw-loc)/scale, -8., 8.)
        out[..., 36] = r.mean((1, 2))[:, None]
        out[..., 37] = (r[:, :, -1]-r[:, :, 0]).mean(1)[:, None]
    for i, query in enumerate(q):
        xy = x[i, mask[i], :2]
        if not _interior_line(xy):
            g, low, contrast = _extend(xy, query, residual[i, mask[i]])
            out[i, :, 8:10] = g
            out[i, :, 24:30] = low
            out[i, :, 30:36] = contrast
        if panel is not None:
            _, low, contrast = _extend(pos[i], query, r[i, :, -1:])
            out[i, :, 38:39] = low
            out[i, :, 39:] = contrast
    out[~valid] = 0.
    return out


def basis(s, z, sites):
    """Return support and query features [objects, locations, 40] in float64.

    Column 0 is an intercept on valid sites. Padded rows are all zero.
    Columns 1-9 describe coordinates and sampling geometry, 10-23 functional
    scores and their affine interactions, 24-35 coarse and fine driver
    contrasts, and 36-39 optional visible measurements. Inputs must use
    unit-square coordinates. Memory use for distances is per object.
    """
    if not isinstance(sites, (int, np.integer)) or sites < 0:
        raise ValueError("invalid sensor count")
    a, b = _inputs(s, sites), _inputs(z, sites)
    if not len(a[0]):
        raise ValueError("support is empty")
    if (a[2] is None) != (b[2] is None):
        raise ValueError("incompatible visible panels")
    stats = _stats(a[0][a[1]][:, 2:])
    panel_stats = None if a[2] is None else _stats(a[2][1].ravel())
    ca, va = _describe(a, stats)
    cb, vb = _describe(b, stats)
    fa, fb = _scores(ca, cb)
    return (_at(s, a, va, fa, panel_stats),
            _at(z, b, vb, fb, panel_stats))
