"""Fixed extra-work reference for the shared flux-defect predictor.

This comparator uses the identical public coarse problem and two-band
preconditioner as defect._run. It spends one or two extra fine-grid local
residual evaluations with no fine-grid inverse or adaptive stopping.
"""
import numpy as np

from . import defect, fields


def third(tokens, q, steps=3):
    """Predict [Q,1] at public query nodes after 2, 3 or 4 fixed updates.

    Two steps reproduce column zero of the reordered flux panel, which is
    column two in the low-level defect.approximations return array.
    """
    if (not isinstance(steps, (int, np.integer)) or steps not in (2, 3, 4)):
        raise ValueError("expected a fixed budget of 2, 3 or 4 steps")
    x, q = np.asarray(tokens, float), np.asarray(q, float)
    if x.shape != (fields.RASTER**2, fields.X_DIM) or not np.isfinite(x).all():
        raise ValueError("invalid coefficient raster")
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError("invalid query positions")
    n, m = defect.N, defect.M
    ij = np.rint(q*(m+1)).astype(np.intp)
    if np.any((ij < 1) | (ij > m)) or not np.allclose(ij/(m+1), q, atol=1.e-7, rtol=0.):
        raise ValueError("expected interior nodes on the common query grid")
    raster = x.reshape(fields.RASTER, fields.RASTER, fields.X_DIM)
    layers = 1+int(raster[..., 8].any())
    a = fields._sample(raster, fields._stencil(n)[0]).reshape(-1, fields.X_DIM)
    z = fields._sample(raster, fields._stencil(m)[0]).reshape(-1, fields.X_DIM)
    coarse, inverse = defect._initial(a, layers)
    _, cubic = defect._maps()
    state = cubic@coarse@cubic.T
    state[:, [0, -1]] = z.reshape(m+2, m+2, -1)[[0, -1], :, 10:10+layers].transpose(2, 0, 1)
    flux = defect._flux(z, layers)
    for _ in range(steps):
        slow, fast = defect._pair(state, flux, inverse)
        state[:, 1:-1, 1:-1] += slow+.75*fast
    return state[0, ij[:, 0], ij[:, 1], None].astype(np.float32)
