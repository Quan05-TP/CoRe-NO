"""Inference-only correction in a supplied, physically admissible basis."""
import math

import torch


@torch.no_grad()
def observable_update(residual, jacobian, *, ridge, precision=None, nuisance=None):
    """Return [B,K] coefficients for the linearized measurement residual.

    Minimize ||sqrt(W) (r - J c - N b)||^2 + ridge ||c||^2 over c and b.
    r [B,M] holds readings minus the frozen prediction. J [B,M,K] is the
    observation Jacobian *after* restricting perturbations to feasible modes.
    W is diagonal, specified by [B,M] inverse variances (default ones).
    Zero precision masks a reading, including any NaN payload on that row.
    N [B,M,D] spans unpenalized nuisances, e.g. ones for a pressure offset.

    The caller supplies the basis and applies any physical trust region.
    Use double precision internally for rank decisions. No SVD gradients
    are taken at zero or repeated singular values.
    """
    if residual.ndim != 2 or residual.dtype not in (torch.float32, torch.float64):
        raise ValueError('expected float32 or float64 residual [B,M]')
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError('ridge must be finite and positive')
    if precision is None:
        precision = torch.ones_like(residual)
    if (precision.shape != residual.shape or not torch.isfinite(precision).all()
            or (precision < 0).any()):
        raise ValueError('expected finite nonnegative precision [B,M]')
    weight = precision.double().sqrt().unsqueeze(-1)

    def whiten(x):
        if x.ndim != 3 or x.shape[:2] != residual.shape or not x.is_floating_point():
            raise ValueError('expected real floating inputs [B,M,channels]')
        y = torch.where(weight > 0, x.double(), 0.) * weight
        if not torch.isfinite(y).all():
            raise ValueError('nonfinite observed value')
        return y

    a, r = whiten(jacobian), whiten(residual.unsqueeze(-1))
    n = whiten(nuisance) if nuisance is not None else None
    if not a.numel():
        return residual.new_zeros(a.shape[0], a.shape[-1])

    # A purely confounded column can have roundoff after projection. Use
    # the original design scale, even if every projected mode vanishes.
    tol = 8 * torch.finfo(a.dtype).eps * max(*a.shape[1:], 0 if n is None else n.size(-1))
    cutoff = tol * torch.linalg.matrix_norm(a, dim=(-2, -1)).unsqueeze(-1)
    if n is not None and n.size(-1):
        q, s, _ = torch.linalg.svd(n, full_matrices=False)
        q = q * (s > tol * s[:, :1]).unsqueeze(1)
        a = a - q @ (q.mT @ a)
        r = r - q @ (q.mT @ r)
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    gain = torch.where(s > cutoff, s / (s.square() + ridge), 0.)
    c = vh.mT @ (gain.unsqueeze(-1) * (u.mT @ r))
    return c.squeeze(-1).to(residual.dtype)
