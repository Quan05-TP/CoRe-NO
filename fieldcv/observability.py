"""Geometry-only diagnostics for extension from samples of one scalar field.

With k(x,z) = exp(-||x-z||^2/(2*length^2)), the noiseless power P(x)
is the RKHS distance from k(x,.) to the span of the measured representers.
For any function f with RKHS norm at most R, the worst-case error of
minimum-norm interpolation at x is R*P(x) before observing any values.
After observing values y, the radius is P(x)*sqrt(R^2 - ||f_min||^2).
The two signs of the normalized projection residual attain this radius.

This conditional statement depends on the kernel, scale, norm bound and
sampling operator. Other objects' measurements are not observations of a
single common field unless a common-field model is justified. No additional
PDE, boundary or dynamical constraints are imposed on the two witnesses.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist


def _coordinates(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
        raise ValueError("expected finite coordinates with shape (n, 2)")
    return a


def _kernel(x, z, length):
    d = cdist(x, z)
    with np.errstate(over="ignore"):
        d /= length
    np.minimum(d, 40., out=d)
    np.square(d, out=d)
    d *= -.5
    return np.exp(d, out=d)


class _Projection:
    def __init__(self, points, length):
        if not np.isscalar(length) or not np.isfinite(length) or length <= 0:
            raise ValueError("expected a positive finite kernel length")
        self.length = float(length)
        self.points, self.first, inv = np.unique(
            _coordinates(points), axis=0, return_index=True, return_inverse=True)
        self.inv = inv.reshape(-1)
        self.gram = _kernel(self.points, self.points, self.length)
        if not len(self.points):
            self.basis = self.gram.copy()
            return
        # No nugget. Discard unresolved spectral directions at machine
        # precision rather than assigning spurious certainty to duplicate sites.
        values, vectors = eigh(self.gram, driver="evd")
        cutoff = 8 * np.finfo(np.float64).eps * len(values) * values[-1]
        live = values > cutoff
        self.basis = vectors[:, live] / np.sqrt(values[live])

    def evaluate(self, q):
        if not len(self.points):
            return np.ones(len(q))
        result = np.empty(len(q))
        # Bound transient memory for a large set of queries.
        chunk = max(1, 1000000 // len(self.points))
        for i in range(0, len(q), chunk):
            sl = slice(i, i + chunk)
            k = _kernel(q[sl], self.points, self.length)
            z = k @ self.basis
            square = 1. - np.einsum("ij,ij->i", z, z)
            # A measured site is exact even when its kernel matrix has
            # unresolved eigenvalues. Values below round-off are unresolved.
            square[k.max(1) == 1.] = 0.
            result[sl] = np.sqrt(np.clip(square, 0., 1.))
        return result


def power(points, queries, length=.15):
    """Return P(x) in [0,1] for each query, as a float64 vector of length m.

    Supply unpadded (n,2) reference sites and (m,2) query coordinates in the
    same units. Duplicates contribute once. An empty (0,2) design returns
    ones. Length is the Gaussian standard deviation in coordinate units.
    Very ill-conditioned designs use a rank-truncated pseudoinverse, so
    differences near the numerical resolution should not be interpreted.
    """
    return _Projection(points, length).evaluate(_coordinates(queries))


def multiscale_power(points, queries, lengths=(.05, .15, .45)):
    """Return separate power curves with shape (number of lengths, m)."""
    scales = tuple(lengths)
    if not scales:
        raise ValueError("provide at least one length")
    return np.stack([power(points, queries, length) for length in scales])


def ambiguity_pair(points, query, evaluation, length=.15, *, radius=1.,
                   values=None, tolerance=1.e-7):
    """Construct two compatible fields on evaluation sites for one query.

    The default observations are all zero. A scalar value per measured
    site can be supplied, including duplicates if identical. The resulting
    fields have target values centered at the minimum-norm interpolant.
    Their half-gap is a conditional minimax lower bound on absolute error
    for estimators using only the supplied samples in this RKHS ball.
    The diagnostic fails if the constructed witnesses cannot numerically
    reproduce the observations to the requested absolute tolerance.
    """
    if not np.isfinite(radius) or radius < 0 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid radius or tolerance")
    point = np.asarray(query, dtype=np.float64)
    if point.shape not in ((2,), (1, 2)):
        raise ValueError("provide one two-dimensional query")
    q = _coordinates(point.reshape(1, 2))
    ev = _coordinates(evaluation)
    fit = _Projection(points, length)
    y = np.zeros(len(fit.inv)) if values is None else np.asarray(values, dtype=np.float64)
    if y.shape != (len(fit.inv),) or not np.isfinite(y).all():
        raise ValueError("expected one finite value per reference site")
    observed = y[fit.first]
    if not np.array_equal(observed[fit.inv], y):
        raise ValueError("conflicting values at a repeated location")
    projection = fit.basis.T @ observed
    norm = float(np.linalg.norm(projection))
    if norm > radius + tolerance:
        raise ValueError("observations exceed the specified RKHS norm bound")
    beta = fit.basis @ projection
    k = _kernel(fit.points, q, fit.length)[:, 0]
    coeff = fit.basis @ (fit.basis.T @ k)
    p = float(fit.evaluate(q)[0])
    slack = np.sqrt(max(0., radius**2 - norm**2))
    factor = slack / p if p else 0.
    residual = k - fit.gram @ coeff
    mismatch = np.abs(fit.gram @ beta - observed) + factor * np.abs(residual)
    error = float(np.max(mismatch, initial=0.))
    if not np.isfinite(error) or error > tolerance:
        raise ArithmeticError("numerically unresolved witness at this kernel length")
    design = _kernel(ev, fit.points, fit.length)
    center = design @ beta
    delta = factor * (_kernel(ev, q, fit.length)[:, 0] - design @ coeff)
    return dict(minus=center-delta, plus=center+delta, power=p,
                half_gap=float(slack*p), target_center=float(k @ beta),
                max_sample_error=error, interpolant_norm=norm,
                unique_sites=len(fit.points), numerical_rank=fit.basis.shape[1])
