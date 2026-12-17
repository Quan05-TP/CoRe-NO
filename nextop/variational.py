"""Reduced weak boundary response for scalar and planar vector fields.

All inputs are public mixed boundary tokens, coordinates and sparse training
labels. The fixed domain is reconstructed once from the first observed point
set. It must have a convex exterior with separated, star-shaped holes, enough
boundary coverage and common geometry across objects. Only the training
targets calibrate response amplitudes and a low-order mean source correction.

Assumptions: constant isotropic coefficients, component-wise Dirichlet or
natural traction/Robin data, no instance-specific body force information.
A pure Neumann problem uses a numerical minimum-norm trace gauge. No part of
this model identifies an arbitrary missing body force or a pressure gauge.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull, Delaunay, cKDTree
import torch
from torch import nn


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _array(t):
    return t.detach().cpu().numpy()


def _contours(xy):
    """Order exterior points including flat sides, then cluster inner loops."""
    hull = ConvexHull(xy)
    planes = hull.equations
    outside = (xy @ planes[:, :2].T + planes[:, 2]).max(1) >= -2.e-6
    parts = [np.flatnonzero(outside)]
    inner = np.flatnonzero(~outside)
    if len(inner):
        _require(len(inner) >= 3, "unresolved inner boundary")
        tree = cKDTree(xy[inner])
        # Farthest-point thinning leaves spacings up to twice the minimum.
        radius = 2.5*np.median(tree.query(xy[inner], k=2)[0][:, 1])
        graph = tree.sparse_distance_matrix(tree, radius, output_type="coo_matrix")
        n, labels = sparse.csgraph.connected_components(graph, directed=False)
        for k in range(n):
            group = inner[labels == k]
            _require(len(group) >= 3, "unresolved inner loop")
            parts.append(group)
    loops = []
    for indices in parts:
        x, y = (xy[indices]-xy[indices].mean(0)).T
        loops.append(indices[np.argsort(np.arctan2(y, x))])
    return loops


def _inside(poly, points):
    """Odd-crossing test for quadrature cells, without evaluating any field."""
    x, y = points.T
    keep = np.zeros(len(points), bool)
    for (a, b), (c, d) in zip(poly, np.roll(poly, -1, axis=0)):
        if b != d:
            keep ^= ((y > b) != (y > d)) & (x < a+(y-b)*(c-a)/(d-b))
    return keep


def _mesh(xy, resolution=26):
    loops = _contours(xy)
    length = np.zeros(len(xy))
    for indices in loops:
        edge = np.linalg.norm(xy[indices]-xy[np.roll(indices, -1)], axis=1)
        length[indices] = .5*(edge+np.roll(edge, 1))

    def interior(points):
        keep = _inside(xy[loops[0]], points)
        for hole in loops[1:]:
            keep &= ~_inside(xy[hole], points)
        return keep

    lo, hi = xy.min(0), xy.max(0)
    width = max(hi-lo)/resolution
    grid = np.mgrid[lo[0]+width/2:hi[0]:width, lo[1]+width/2:hi[1]:width]
    sample = grid.reshape(2, -1).T
    valid = interior(sample) & (cKDTree(xy).query(sample)[0] > .35*width)
    _require(valid.any(), "no resolved interior")
    nodes = np.vstack((xy, sample[valid]))
    cells = Delaunay(nodes).simplices
    cells = cells[interior(nodes[cells].mean(1))]
    _require(len(np.unique(cells)) == len(nodes), "disconnected or unused mesh node")
    return nodes, cells, length, len(loops)-1


def _stiffness(nodes, cells, channels, ratio):
    """Linear triangle gradient energy or isotropic symmetric-strain energy.

    Vector modes set mu=1 and lambda=ratio. A negative ratio marks two
    uncoupled scalar solves as a control, not a negative material constant.
    Degrees of freedom use node-major, component-minor order.
    """
    p = nodes[cells]
    dx, dy = (np.roll(p, -1, axis=1)-np.roll(p, 1, axis=1)).transpose(2, 0, 1)
    area2 = dx[:, 1]*dy[:, 2]-dx[:, 2]*dy[:, 1]
    _require((area2 > 1.e-14).all(), "degenerate triangle")
    gx, gy = dy/area2[:, None], -dx/area2[:, None]

    def outer(a, b):
        return a[:, :, None]*b[:, None, :]

    scalar = outer(gx, gx)+outer(gy, gy)
    if channels == 1:
        element = scalar
    elif ratio < 0.:
        element = np.kron(scalar, np.eye(2))
    else:
        ex = np.zeros((len(cells), 6))
        ey = np.zeros_like(ex)
        shear = np.zeros_like(ex)
        ex[:, ::2], ey[:, 1::2] = gx, gy
        shear[:, ::2], shear[:, 1::2] = gy, gx
        div = ex+ey
        element = (2.*outer(ex, ex) + 2.*outer(ey, ey)
                   + outer(shear, shear) + ratio*outer(div, div))
    terms = element*(.5*area2[:, None, None])
    ids = (cells[:, :, None]*channels + np.arange(channels)).reshape(len(cells), -1)
    i, j = np.broadcast_arrays(ids[:, :, None], ids[:, None, :])
    size = len(nodes)*channels
    return sparse.coo_matrix((terms.ravel(), (i.ravel(), j.ravel())),
                             shape=(size, size)).tocsc()


def _condense(matrix, n):
    """Unforced interior extension E and discrete boundary energy S."""
    ext = -splu(matrix[n:, n:]).solve(matrix[n:, :n].toarray())
    trace = matrix[:n, :n].toarray()+matrix[:n, n:]@ext
    return ext, .5*(trace+trace.T)


def _solve(a, rhs):
    try:
        factor = linalg.cho_factor(a, check_finite=False)
        if abs(np.diag(factor[0])).min() > 1.e-6*abs(np.diag(factor[0])).max():
            return linalg.cho_solve(factor, rhs, check_finite=False)
    except linalg.LinAlgError:
        pass
    # Explicitly reject numerically null rigid or constant trace modes.
    return linalg.pinvh(a, rtol=1.e-10, check_finite=False)@rhs


def _trace(energy, length, bc, scale):
    """Condensed weak solve, separating prescribed-value and traction lifts.

    For B objects and n trace dofs, output shape is [B, 2, n]. Identical
    hard masks and Robin coefficients share a factorization across objects.
    An absent component (0,0,0) has zero natural traction.
    """
    alpha, natural, g = bc.transpose(2, 0, 1)
    hard = (natural == 0) & (alpha != 0.)
    prescribed = np.divide(g, alpha, where=hard, out=np.zeros_like(g))
    lump = scale*length
    robin = np.where(natural != 0, alpha*lump, 0.)
    load = np.where(natural != 0, g*lump, 0.)
    out = np.zeros((len(bc), 2, len(energy)))
    out[:, 0] = prescribed
    groups = {}
    for i in range(len(bc)):
        groups.setdefault((hard[i].tobytes(), robin[i].tobytes()), []).append(i)
    for rows in groups.values():
        i = rows[0]
        unknown = np.flatnonzero(~hard[i])
        if not len(unknown):
            continue
        fixed = np.flatnonzero(hard[i])
        a = energy[np.ix_(unknown, unknown)]
        a.flat[::len(a)+1] += robin[i, unknown]
        b = -energy[np.ix_(unknown, fixed)] @ prescribed[np.ix_(rows, fixed)].T
        rhs = np.column_stack((b, load[np.ix_(rows, unknown)].T))
        solution = _solve(a, rhs)
        out[np.ix_(rows, [0, 1], unknown)] = solution.T.reshape(2, len(rows), -1).transpose(1, 0, 2)
    return out

def _inputs(batch, channels=None):
    _require(not any(key in batch for key in ("y", "y8")) and
             all(k not in batch or batch[k].numel() == 0 for k in ("sy", "sx")),
             "expected external boundary data only")
    x = _array(batch["x"]).astype(float)
    xm = _array(batch["xm"]).astype(bool)
    cm = _array(batch["cm"]).astype(bool)
    q = _array(batch["q"]).astype(float)
    c = int(cm[0].sum()) if channels is None else channels
    _require(c in (1, 2) and cm.shape == (len(x), 4) and
             np.all(cm == (np.arange(4) < c)), "scalar or two-component field required")
    _require(x.ndim == 3 and x.shape[2] == 8 and xm.shape == x.shape[:2]
             and xm.sum(1).min() >= 4 and np.isfinite(x[xm]).all(),
             "invalid boundary positions or coefficients")
    _require(q.ndim == 3 and q.shape[0] == len(x) and q.shape[-1] == 2,
             "invalid query coordinates")
    if not np.isfinite(q).all():
        mask = _array(batch["w"]) > 0
        _require(mask.shape == q.shape[:2] and np.isfinite(q[mask]).all(),
                 "invalid active query positions")
        q[~mask] = 0.
    return x, xm, q, c


def _aligned(x, xm, xy, channels):
    # The usual fixed panel needs no resampling. For a permuted or slightly
    # different FPS panel use nearest public samples on the canonical mesh.
    if (x.shape[1] == len(xy) and xm.all() and
            np.allclose(x[..., :2], xy, rtol=0., atol=1.e-7)):
        token = x
    else:
        token = []
        separation = cKDTree(xy).query(xy, k=2)[0][:, 1]
        for row, keep in zip(x, xm):
            r = row[keep]
            distance, index = cKDTree(r[:, :2]).query(xy)
            _require(distance.max() <= 3.*np.median(separation),
                     "boundary geometry changed or sparsely observed")
            token.append(r[index])
        token = np.stack(token)
    bc = token[..., 2:2+3*channels].reshape(len(x), -1, 3)
    _require(np.isin(bc[..., 1], (0., 1.)).all(), "invalid natural boundary flag")
    return bc


def _locate(nodes, q):
    """Barycentric weights. Project roundoff outside the hull to a node."""
    triangulation = Delaunay(nodes)
    pts = q.reshape(-1, 2)
    ids = triangulation.find_simplex(pts)
    v = triangulation.transform[ids]
    uv = np.einsum("nij,nj->ni", v[:, :2], pts-v[:, 2])
    bary = np.column_stack((uv, 1.-uv.sum(1)))
    indices = triangulation.simplices[ids].astype(np.int64)
    if (ids < 0).any():
        missing = ids < 0
        indices[missing] = cKDTree(nodes).query(pts[missing])[1][:, None]
        bary[missing] = [1., 0., 0.]
    shape = (*q.shape[:2], 3)
    return indices.reshape(shape), bary.reshape(shape)


def _modes(channels):
    # Input positions are unit-normalized. The normal derivative changes
    # with physical length, affecting both the natural load and Robin term.
    return ((0., 1.), (0., 2.)) if channels == 1 else (
        (-1., 2.), (.5, 2.), (2., 2.), (8., 2.))


def _features(nodes, length, ext, energy, x, xm, q, channels):
    xy = nodes[:len(length)]
    bc = _aligned(x, xm, xy, channels)
    ids, w = _locate(nodes, q)
    row = np.arange(len(q))[:, None, None]
    result = []
    for k, (_, scale) in enumerate(_modes(channels)):
        trace = _trace(energy[k], np.repeat(length, channels), bc, scale)
        # Only nodal fields and three barycentric neighbors per query are
        # materialized. There is no query-by-query attention matrix.
        inner = (trace.reshape(-1, trace.shape[2])@ext[k].T).reshape(len(q), 2, -1)
        nodal = np.concatenate((trace, inner), axis=2).reshape(len(q), 2, len(nodes), channels)
        for part in (0, 1):
            value = nodal[:, part][row, ids]
            result.append(np.einsum("bqjc,bqj->bqc", value, w))
    return np.stack(result, axis=-1)


def _trend(q, order=0):
    if order:
        c=np.cos(np.pi*q[...,None]*np.arange(order+1))
        return (c[:,:,0,:,None]*c[:,:,1,None,:]).reshape(*q.shape[:2],-1)
    x, y = (2.*q-1.).transpose(2, 0, 1)
    return np.stack([np.ones_like(x), x, y, x*x, x*y, y*y, (1.-x*x)*(1.-y*y)], -1)


def _calibrate(features, q, labels, weight, order=0):
    """Weighted pooled fit in standardized label units, separately per channel."""
    root = np.sqrt(weight.ravel()/weight.sum())
    trend = _trend(q, order)
    coeff = []
    for c in range(features.shape[2]):
        design = np.concatenate((features[..., c, :], trend), axis=2)
        design = design.reshape(len(root), -1)*root[:, None]
        y = labels[..., c].ravel()*root
        scale = np.linalg.norm(design, axis=0)
        scale = np.where(scale > 1.e-12, scale, 1.)
        # A small ridge stabilizes the nearly collinear scale and material
        # responses. The intercept absorbs the training standardization.
        penalty = np.eye(len(scale))*.001
        penalty[-trend.shape[-1], -trend.shape[-1]] = 0.
        system = np.vstack((design/scale, penalty))
        rhs = np.r_[y, np.zeros(len(scale))]
        coeff.append(np.linalg.lstsq(system, rhs, rcond=1.e-11)[0]/scale)
    return np.stack(coeff)


class Variational(nn.Module):
    """CPU reduced-order reference with no learned neural parameters.

    All fitted state lives in PyTorch buffers. The CPU solve also accepts
    device batches, moving only public inputs and the resulting predictions.
    Load a saved state into an instance with the same mesh and channel count.
    """
    def __init__(self, train, order=0):
        super().__init__()
        self.order = order
        public = {k: v for k, v in train.items() if k != "y"}
        x, xm, q, channels = _inputs(public)
        xy = x[0, xm[0], :2]
        _require(len(xy) == len(np.unique(xy, axis=0)), "duplicate boundary nodes")
        nodes, cells, length, holes = _mesh(xy)
        modes = []
        for ratio, _ in _modes(channels):
            if channels == 1 and modes:
                modes.append(modes[0])
            else:
                K = _stiffness(nodes, cells, channels, ratio)
                modes.append(_condense(K, len(xy)*channels))
        ext, energy = map(np.stack, zip(*modes))
        w = _array(train["w"]).astype(float)
        y = _array(train["y"]).astype(float)
        _require(w.shape == q.shape[:2] and y.shape == (*w.shape, 4) and
                 np.isfinite(w).all() and (w >= 0).all() and (w.sum(1) > 0).all()
                 and np.isfinite(y[w > 0]).all(), "invalid training labels or weights")
        q[w == 0] = 0.
        y[w == 0] = 0.
        f = _features(nodes, length, ext, energy, x, xm, q, channels)
        coef = _calibrate(f, q, y, w/w.sum(1, keepdims=True), order)
        for name, value in dict(nodes=nodes, length=length, ext=ext, energy=energy,
                                coef=coef, holes=np.array(holes)).items():
            self.register_buffer(name, torch.from_numpy(value))

    @torch.no_grad()
    def forward(self, public):
        channels = len(self.coef)
        x, xm, q, _ = _inputs(public, channels)
        nodes, length, ext, energy, coef = map(_array, (
            self.nodes, self.length, self.ext, self.energy, self.coef))
        features = _features(nodes, length, ext, energy, x, xm, q, channels)
        trend = _trend(q, self.order)
        result = np.zeros((*q.shape[:2], 4), np.float32)
        for c in range(channels):
            design = np.concatenate((features[..., c, :], trend), axis=2)
            result[..., c] = design @ coef[c]
        _require(np.isfinite(result).all(), "nonfinite variational prediction")
        return torch.from_numpy(result).to(device=public["x"].device)
