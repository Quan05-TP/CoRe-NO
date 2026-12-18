"""Regularized interpolation and mesh-error transport on shared coarse fields.

Three second-order approximations, at 8, 12, and 18 interior sites per axis,
are sufficient. No fitted coefficients, additional solves, or internal labels
enter the estimator. The target is the declared reference mesh, not a supplied
fine-grid solution. The reported levels are correlated diagnostics: each
corrected estimate uses the *same* three coarse fields.
"""
import numpy as np

from . import fields


LEVELS = (18, 12, 8)


def _weights(t):
    """Cubic Hermite interpolation using centered nodal slopes."""
    return np.stack((-.5*t*(1.-t)**2, 1.-2.5*t*t+1.5*t**3,
                     .5*t+2.*t*t-1.5*t**3, -.5*t*t*(1.-t)), 1)


def _local(grid, q):
    """Damp the high-order correction near underresolved walls.

    Use a one-cell linear ghost extension so affine fields are exact even
    in the first and last grid cells. Taper the cubic correction from a
    half strength at each wall to full strength at two cells away.
    """
    n = len(grid)-1
    position = q.astype(float)*n
    base = np.minimum(position.astype(np.intp), n-1)
    wx, wy = map(_weights, (position-base).T)
    stencil = base[..., None]+np.arange(4)
    a = np.pad(grid[..., 0], 1, mode="reflect", reflect_type="odd")
    values = a[stencil[:, 0, :, None], stencil[:, 1, None, :]]
    cubic = np.einsum("qi,qij,qj->q", wx, values, wy)
    linear = fields._sample(grid, q)[:, 0]
    gap = np.minimum(position, n-position).min(1)
    strength = .5+.5*np.clip(gap/2., 0., 1.)
    return linear, linear+strength*(cubic-linear)


def _correct(local, q, confidence):
    """Fit a common truncation coefficient on the finest anchored scale.

    For interpolated values v_i ~ u + b h_i^2, regress differences from
    v_18 on h_i^2-h_18^2 and shrink the slope. A regularizer of half the
    normal-equation diagonal limits transfer of unresolved interfaces.
    Apply this same slope to each approximation to transport it toward
    the target spacing. A smooth wall taper avoids extrapolating an exact
    prescribed boundary with interior data.
    """
    h2 = 1./(np.asarray(LEVELS)+1.)**2
    ds = h2[1:]-h2[0]
    slope = (local[:, 1:]-local[:, :1])@ds/(1.5*(ds@ds))
    wall = np.clip(np.minimum(q, 1.-q).min(1)*(LEVELS[-1]+1), 0., 1.)
    shift = 1./(fields.GRID+1.)**2-h2
    return local + (wall*confidence*slope)[:, None]*shift


def approximations(tokens, q):
    """Return [Q,6] float32 for one public object, no fine solve.

    Columns are corrected 18, bilinear 18/12/8, and corrected 12/8.
    For sharing intermediate solves use from_grids() with the public fields.
    """
    tokens = np.asarray(tokens)
    if tokens.shape != (fields.RASTER**2, fields.X_DIM) or not np.isfinite(tokens).all():
        raise ValueError("expected one finite coefficient raster")
    return from_grids({n: fields._solve(tokens, n) for n in LEVELS}, q)


def from_grids(grids, q):
    """Apply postprocessing only, accepting shared, already-computed grids."""
    q = np.asarray(q)
    if (q.ndim != 2 or q.shape[1] != 2 or not len(q) or not np.isfinite(q).all()
            or np.any((q < 0.) | (q > 1.))):
        raise ValueError("queries must be finite unit-square positions")
    if set(grids) != set(LEVELS):
        raise ValueError("expected precisely the public levels")
    pairs = []
    for n in LEVELS:
        grid = np.asarray(grids[n])
        if grid.shape != (n+2, n+2, 2) or not np.isfinite(grid).all():
            raise ValueError("invalid coarse grid")
        pairs.append(_local(grid, q))
    linear, local = [np.column_stack(cols) for cols in zip(*pairs)]
    # Resolve incoming energy by sine mode. A boundary harmonic with fewer
    # than four intervals per full oscillation on the coarsest grid is a
    # poor predictor of the finest-grid error. Downweight those responses.
    wall = np.asarray(grids[LEVELS[0]])[[0, -1], 1:-1, :].transpose(0, 2, 1)
    wall = wall.reshape(-1, LEVELS[0])
    j = np.arange(1, LEVELS[0]+1)
    coeff = wall@np.sin(np.pi*np.outer(j, j)/(LEVELS[0]+1))
    power = np.sum(coeff**2, axis=0)
    unresolved = power[2*j > LEVELS[-1]+1].sum()/(power.sum()+1.e-24)
    confidence = 1.-.75*unresolved
    corrected = _correct(local, q, confidence)
    return np.column_stack((corrected[:, 0], linear, corrected[:, 1:])).astype("f4")
