"""Finite-dimensional observability of y = g.T @ C @ phi(q), one channel.

The feature maps and Euclidean coefficient norm are fixed in advance. This
is a conditional statement about that trial space, not PDE uniqueness or a
bound for an arbitrary network. Run python -B -m nextop.identifiability
from research423 for two controlled examples.
"""
from dataclasses import dataclass
import json

import numpy as np


def _rows(g, phi, weights=None):
    """Index valid rows without replicating the drivers over every site."""
    g, phi = np.asarray(g, float), np.asarray(phi, float)
    if (g.ndim != 2 or phi.ndim not in (2, 3) or len(g) != len(phi)
            or not g.shape[1] or not phi.shape[-1]):
        raise ValueError("expected g[n,d] and phi[n,k] or phi[n,l,k]")
    shape = phi.shape[:-1]
    w = np.ones(shape) if weights is None else np.asarray(weights, float)
    if w.shape != shape or not np.isfinite(w).all() or np.any(w < 0) or not w.any():
        raise ValueError("expected finite nonnegative weights with positive mass")
    idx = np.flatnonzero(w)
    return g, phi.reshape(-1, phi.shape[-1]), w, idx


def _blocks(rows, chunk, dims):
    g, phi, w, idx = rows
    if (g.shape[1], phi.shape[1]) != dims:
        raise ValueError("trial space dimensions differ from the fitted design")
    sites = len(phi)//len(g)
    for start in range(0, len(idx), chunk):
        j = idx[start:start+chunk]
        a = (g[j//sites, :, None]*phi[j, None, :]).reshape(len(j), -1)
        if not np.isfinite(a).all():
            raise ValueError("nonfinite feature in an active row")
        yield j, a, np.sqrt(w.ravel()[j])


def _compress(r, block):
    # QR preserves all residual norms. Never form a sample-by-sample Gram
    # matrix or square the condition number via the normal equations.
    return np.linalg.qr(block if r is None else np.vstack((r, block)), mode="r")


@dataclass(frozen=True)
class Certificate:
    dims: tuple
    chunk: int
    design: np.ndarray
    labels: np.ndarray
    basis: np.ndarray
    spectrum: np.ndarray
    center: np.ndarray
    cutoff: float

    @property
    def rank(self):
        return len(self.basis)

    @property
    def condition(self):
        """Condition number on resolved modes. Nullity is reported separately."""
        return float(self.spectrum[0]/self.spectrum[-1]) if self.rank else np.inf

    @property
    def nullity(self):
        return len(self.center)-self.rank

    @property
    def residual(self):
        return float(np.linalg.norm(self.design @ self.center - self.labels))

    def evaluate(self, g, phi, radius=1., noise=0.):
        """Pointwise predictions and deterministic bounds for ||C||_F <= radius.

        noise bounds the weighted observation error in L2. For query row b,
        the truncated pseudoinverse error is at most
        radius * ||(I-P)b|| + noise * ||b A^+||, P the resolved row projector.
        The two terms use orthogonal parameter modes and measurement noise,
        respectively. This prior bound does not assume an exact label fit.
        """
        if not np.isfinite([radius, noise]).all() or min(radius, noise) < 0:
            raise ValueError("invalid coefficient radius or noise budget")
        rows = _rows(g, phi)
        shape = rows[2].shape
        out = {k: np.empty(shape) for k in ("prediction", "unresolved", "gain")}
        for j, b, _ in _blocks(rows, self.chunk, self.dims):
            h = b @ self.basis.T
            out["prediction"].flat[j] = b @ self.center
            out["unresolved"].flat[j] = np.linalg.norm(b - h @ self.basis, axis=1)
            out["gain"].flat[j] = np.linalg.norm(h/self.spectrum, axis=1)
        out["bound"] = radius*out["unresolved"] + noise*out["gain"]
        return out

    def witness(self, g, phi, radius=1., weights=None, *, tolerance=1.e-9):
        """Construct two compatible operators for a hidden region.

        The returned matrices have identical observed inputs and reproduce
        observed labels to the stated absolute weighted L2 tolerance. For
        exact rank and consistent data, the minimax hidden-region weighted
        RMSE is sqrt(radius^2-||center||^2) * ||B(I-P)||_2 where B is the
        square-root weighted query design with unit total mass. Opposite
        perturbations in its top right singular direction attain this
        half-gap. A numerically truncated direction may not be a true null
        vector. Refuse to certify if either witness misses the tolerance.
        """
        if not np.isfinite([radius, tolerance]).all() or radius < 0 or tolerance <= 0:
            raise ValueError("invalid radius or tolerance")
        norm = np.linalg.norm(self.center)
        if norm > radius + tolerance or self.residual > tolerance:
            raise ValueError("no compatible minimum-norm solution within tolerance")
        rows = _rows(g, phi, weights)
        mass = rows[2].sum()
        if not np.isfinite(mass):
            raise ValueError("nonfinite weight sum")
        r = None
        for _, b, root in _blocks(rows, self.chunk, self.dims):
            r = _compress(r, b*(root/np.sqrt(mass))[:, None])
        hidden = r - (r @ self.basis.T) @ self.basis
        _, singular, vh = np.linalg.svd(hidden, full_matrices=False)
        v = vh[0] - (vh[0] @ self.basis.T) @ self.basis
        slack = np.sqrt(max(0., radius-norm)*(radius+norm))
        delta = np.zeros_like(self.center)
        if self.nullity and np.linalg.norm(v) > .5 and singular[0] > 0:
            delta = slack*v/np.linalg.norm(v)
        pair = np.stack((self.center-delta, self.center+delta))
        err = np.linalg.norm(pair @ self.design.T - self.labels, axis=1).max()
        if (not np.isfinite(err) or err > tolerance or
                np.linalg.norm(pair, axis=1).max() > radius+tolerance):
            raise ArithmeticError("unresolved numerical direction violates witness tolerance")
        return dict(minus=pair[0].reshape(self.dims), plus=pair[1].reshape(self.dims),
                    half_gap=float(np.linalg.norm(r @ delta)), max_sample_error=float(err),
                    center_norm=float(norm), tolerance=float(tolerance))


def fit(g, phi, values=None, weights=None, *, rtol=None, chunk=2048):
    """Compute a reusable certificate by streaming QR then a reduced SVD.

    Use g[n,d] and phi[n,l,k] for l sites per object or phi[n,k] for
    individually paired rows. Scalar labels and weights match phi.shape[:-1].
    Zero-weight rows are ignored. Omitted labels default to zero for an
    experiment-design witness. Weights are precisions in the observation
    norm and are not automatically normalized. Memory for linear algebra is
    O(p^2 + chunk*p), p=d*k. No explicit nullspace basis is needed.
    """
    if not isinstance(chunk, (int, np.integer)) or chunk <= 0:
        raise ValueError("positive chunk size required")
    rows = _rows(g, phi, weights)
    dims = (rows[0].shape[1], rows[1].shape[1])
    y = np.zeros_like(rows[2]) if values is None else np.asarray(values, float)
    if y.shape != rows[2].shape or not np.isfinite(y.ravel()[rows[3]]).all():
        raise ValueError("expected one finite label per active row")
    if rtol is None:
        rtol = np.finfo(float).eps*max(len(rows[3]), dims[0]*dims[1])
    if not np.isfinite(rtol) or not 0 <= rtol < 1:
        raise ValueError("invalid relative cutoff")
    r = None
    for j, a, root in _blocks(rows, chunk, dims):
        block = np.column_stack((a, y.ravel()[j]))*root[:, None]
        r = _compress(r, block)
    design, labels = r[:, :-1], r[:, -1]
    u, s, vh = np.linalg.svd(design, full_matrices=False)
    cutoff = float(rtol*s[0])
    keep = s > cutoff
    basis, spectrum = vh[keep], s[keep]
    center = basis.T @ ((u[:, keep].T @ labels)/spectrum)
    return Certificate(dims, chunk, design, labels, basis, spectrum, center, cutoff)


def demo():
    """A missing spatial mode versus a missing driver and space interaction."""
    eye = np.eye(2)
    query = eye[1:]
    for name, g, phi in (
            ("missing_region", eye, eye[[0, 0]]),
            ("unpaired_modes", eye[[0, 0, 1]], eye[[0, 1, 0]]),
            ("weak_measurement", eye[[0, 0, 1, 1]], eye[[0, 1, 0, 1]]*[1., .001]),
            ("complete", eye[[0, 0, 1, 1]], eye[[0, 1, 0, 1]])):
        cert = fit(g, phi)
        gap = cert.witness(query, query)["half_gap"]
        out = cert.evaluate(query, query, noise=.001)
        yield dict(scenario=name, rank=cert.rank, nullity=cert.nullity,
                   condition=cert.condition, half_gap=gap,
                   gain=float(out["gain"][0]), bound=float(out["bound"][0]))


if __name__ == "__main__":
    print(json.dumps(list(demo()), indent=2, allow_nan=False))
