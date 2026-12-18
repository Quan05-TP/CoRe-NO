"""Two fixed residual corrections from one 18 x 18 interior approximation.

Use the same known coefficients and boundary traces as unified.fields.
Only the 18 x 18 system is factored. The 36 x 36 level uses local fluxes
and tensor-product transfers. There is no fine solve, convergence test,
target observation, or learned coefficient in the predictor.
"""
from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import fields


N = 18
M = fields.GRID


@lru_cache(maxsize=1)
def _maps():
    u = np.linspace(0., N+1., M+2)
    i = np.minimum(u.astype(int), N)
    t = u-i
    rows = np.arange(len(u))
    linear = np.zeros((M+2, N+2))
    linear[rows, i] = 1.-t
    linear[rows, i+1] = t
    basis = np.stack([-.5*t*(1.-t)**2, 1.-2.5*t*t+1.5*t**3,
                      .5*t+2.*t*t-1.5*t**3, -.5*t*t*(1.-t)], axis=1)
    # Linear ghost extension makes the prolongation exact for affine data.
    eye = np.pad(np.eye(N+2), ((1, 1), (0, 0)), mode="reflect", reflect_type="odd")
    cubic = np.einsum("ij,ijk->ik", basis, eye[i[:, None]+np.arange(4)])
    return linear, cubic


def _initial(z, layers):
    _, center, *_ = fields._stencil(N)
    a, b = fields._system(N, z, 0)
    if layers == 2:
        d, rhs = fields._system(N, z, 1)
        cross = sparse.diags(-z[center, 8])
        a = sparse.bmat([[a, cross], [cross, d]], format="csc")
        b = np.r_[b, rhs]
    inverse = splu(a)
    u = inverse.solve(b)
    rate = z[center, 7]
    if rate.any():
        for _ in range(16):
            sink = rate*abs(u)**3
            residual = a@u+sink*u-b
            if np.linalg.norm(residual, np.inf) <= 1.e-10*(1.+np.linalg.norm(b, np.inf)):
                break
            inverse = splu(a+sparse.diags(4.*sink, format="csc"))
            u -= inverse.solve(residual)
        else:
            raise ArithmeticError("nonlinear coarse solve failed")
    result = np.zeros((layers, N+2, N+2))
    result[:, 1:-1, 1:-1] = u.reshape(layers, N, N)
    result[:, [0, -1]] = z.reshape(N+2, N+2, -1)[[0, -1], :, 10:10+layers].transpose(2, 0, 1)
    return result, inverse


def _flux(z, layers):
    """Assemble four interior face multipliers, never a fine inverse."""
    _, center, neighbors, *_ = fields._stencil(M)
    k = z[:, 2:2+layers].T
    face = 2./(1./k[:, center, None]+1./k[:, neighbors])
    if layers == 1 and z[0, 4:6].any():
        vx, vy = z[0, 4:6]
        p = np.array([-vx, vx, -vy, vy])/((M+1)*face)
        face *= np.divide(p, np.expm1(p), out=np.ones_like(p), where=p != 0.)
    face = (face*(M+1)**2).reshape(layers, M, M, 4)
    coeff = z[center].reshape(M, M, -1)
    coupling, radiation = coeff[..., 8], coeff[..., 7]
    decay = coeff[..., [6, 9][:layers]].transpose(2, 0, 1)
    source = coeff[..., 12:12+layers].transpose(2, 0, 1)
    diag = face.sum(-1)+decay+coupling
    return face, diag, source, coupling, radiation


def _defect(field, flux):
    """Return the local source imbalance and diagonal-Jacobian update."""
    face, diag, source, coupling, radiation = flux
    u = field[:, 1:-1, 1:-1]
    residual = (source-diag*u + face[..., 0]*field[:, :-2, 1:-1]
                + face[..., 1]*field[:, 2:, 1:-1] + face[..., 2]*field[:, 1:-1, :-2]
                + face[..., 3]*field[:, 1:-1, 2:])
    if len(field) == 2:
        residual += coupling*u[::-1]
    elif radiation.any():
        sink = radiation*abs(u)**3
        residual -= sink*u
        diag = diag+4.*sink
    return residual, residual/diag


def _pair(field, flux, inverse):
    """One residual evaluation followed by two additive frequency bands."""
    p = _maps()[0][1:-1, 1:-1]
    mass = ((N+1.)/(M+1.))**2
    residual, local = _defect(field, flux)
    rhs = mass*(p.T@residual@p)
    correction = inverse.solve(rhs.ravel()).reshape(len(field), N, N)
    smooth = p@correction@p.T
    # Remove the low-frequency part of Jacobi already handled by the
    # coarse operator. The high-frequency smoother uses a fixed damping.
    fast = local - p@(mass*(p.T@local@p))@p.T
    return smooth, fast


def _run(tokens, damp=.75):
    tokens = np.asarray(tokens, float).reshape(fields.RASTER, fields.RASTER, fields.X_DIM)
    layers = 1+int(tokens[..., 8].any())
    a = fields._sample(tokens, fields._stencil(N)[0]).reshape(-1, fields.X_DIM)
    z = fields._sample(tokens, fields._stencil(M)[0]).reshape(-1, fields.X_DIM)
    coarse, inverse = _initial(a, layers)
    linear, cubic = _maps()
    state = cubic@coarse@cubic.T
    out = [state[0, 1:-1, 1:-1].copy()]
    state[:, [0, -1]] = z.reshape(M+2, M+2, -1)[[0, -1], :, 10:10+layers].transpose(2, 0, 1)
    flux = _flux(z, layers)
    slow, fast = _pair(state, flux, inverse)
    low = out[0]+slow[0]
    high = out[0]+damp*fast[0]
    state[:, 1:-1, 1:-1] += slow+damp*fast
    out.append(state[0, 1:-1, 1:-1].copy())
    slow, fast = _pair(state, flux, inverse)
    state[:, 1:-1, 1:-1] += slow+damp*fast
    out.extend((state[0, 1:-1, 1:-1], (linear@coarse[0]@linear.T)[1:-1, 1:-1],
                low, high))
    return np.stack(out, axis=2)


def approximations(tokens, q):
    """Cubic 18, first/second corrections, bilinear 18, low/high-only fields."""
    q = np.asarray(q, float)
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError("invalid query array")
    cells = np.rint(q*(M+1)).astype(np.intp)
    if not np.allclose(cells/(M+1), q, rtol=0., atol=1.e-7) or np.any((cells < 1) | (cells > M)):
        raise ValueError("expected interior nodes on the common query grid")
    if np.shape(tokens) != (fields.RASTER**2, fields.X_DIM) or not np.isfinite(tokens).all():
        raise ValueError("invalid inputs")
    value = _run(tokens)
    return value[cells[:, 0]-1, cells[:, 1]-1].astype("f4")
