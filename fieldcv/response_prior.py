"""Position-dependent responses to observed drivers, with support-fitted scaling.

The kernel choices are a dictionary of possible responses. They do not
identify a boundary condition, the direction of time, or a governing PDE.
All amplitudes and geometric information come from the visible inputs.
"""
import numpy as np
from scipy.spatial.distance import cdist

from .driver_basis import _inputs, _interior_line, _stats


def _partition(v):
    """Find a nonconstant indicator using only the pooled reference inputs."""
    binary = np.all((v == 0.) | (v == 1.), axis=0)
    balanced = np.minimum(v.mean(0), 1.-v.mean(0))
    active = binary & (balanced > .01)
    if not active.any():
        return None
    return int(np.where(active, balanced, -1.).argmax())


def _geometry(q, out):
    u, v = (q*2.-1.).T
    out[:, :10] = np.column_stack((np.ones_like(u), u, v, u*v,
                                   u*u, v*v, u*u*v, u*v*v, u**3, v**3))


def _sequence(xy, values, q, out):
    """Causal-direction agnostic exponential memories along an interior line."""
    axis = np.argmax(np.ptp(xy, axis=0))
    t = xy[:, axis]
    t = (t-t.min())/max(np.ptp(t), 1.e-8)
    depth = np.clip(q[:, 1-axis:2-axis], 0., 1.)
    out[:, 10:15] = np.column_stack([np.exp(-depth/r) for r in (.04,.12,.4)]
                                    + [np.exp(-(1.-depth)/r) for r in (.08,.3)])
    out[:, 15:21] = values.mean(0)
    # A deeper query can represent a longer memory. Both time orientations
    # are candidates because the encoding alone does not specify causality.
    for j, lag in enumerate((t, 1.-t)):
        for k, tau in enumerate((.025+.18*depth, .12+.8*depth)):
            a = np.exp(-lag/tau)
            offset = 21+6*(2*j+k)
            out[:, offset:offset+6] = (a @ values)/a.sum(1, keepdims=True)
    out[:, 45:51] = values.std(0)*np.exp(-2.*depth)
    out[:, 51:57] = out[:, 15:21]*depth


def _spatial(xy, values, gate, q, out):
    """Local, broad and signed layer-potential features on sampled contours."""
    d2 = cdist(q, xy, "sqeuclidean")
    near = d2.argmin(1)
    off = q-xy[near]
    height = np.sqrt(d2[np.arange(len(q)), near, None])
    # Normalized query displacement and decays relative to the nearest
    # observed driver. Neither a given wall normal nor a closed mesh is needed.
    radius = np.sqrt(height*height+.02**2)
    out[:, 10:12] = off/radius
    out[:, 12:13] = height
    out[:, 13:14] = np.exp(-height/.04)
    out[:, 14:15] = np.exp(-height/.2)
    out[:, 15:21] = values.mean(0)
    # 2-D free-space logarithmic and screened kernels. Uniform quadrature
    # over the supplied samples is shared by all predictions.
    log = -.5*np.log(d2+.015**2)/len(xy)
    inv = 1./(d2+.015**2)
    local = inv*np.sqrt(inv)
    local /= local.sum(1, keepdims=True)
    out[:, 21:27] = local @ values
    out[:, 27:33] = log @ values
    if gate is not None:
        # Joint moments with the observed indicator distinguish two profiles
        # with equal pooled amplitude and different assignments to the regions.
        marked = gate[:, None]*values
        out[:, 33:39] = local @ marked
        out[:, 39:45] = log @ marked
    else:
        # Independent of absolute magnitudes, expose directional gradients of
        # external drivers via derivatives of the logarithmic kernel.
        for j in range(2):
            derivative = inv*(xy[:,j]-q[:,j,None])/len(xy)
            out[:, 33+6*j:39+6*j] = np.arcsinh(derivative @ values)
    out[:, 45:51] = out[:, 21:27]*out[:, 13:14]
    out[:, 51:57] = out[:, 15:21]*out[:, 14:15]


def _sensors(pos, history, q, out):
    """Externally measured panel. Masking occurs before this function."""
    d2 = cdist(q, pos, "sqeuclidean")
    radius = np.sqrt(d2.min(1, keepdims=True)+.01**2)
    weight = 1./(d2+.01**2)
    weight /= weight.sum(1, keepdims=True)
    current = history[:, -1:]
    local = weight @ current
    out[:, 57:58] = current.mean()
    out[:, 58:59] = local
    out[:, 59:60] = local*np.exp(-radius/.1)
    out[:, 60:61] = weight @ (current-history[:, :1])
    out[:, 61:62] = (-.5*np.log(d2+.01**2) @ current)/len(pos)
    out[:, 62:63] = weight @ current**2
    for j in range(2):
        out[:, 63+j:64+j] = (weight*(pos[:,j]-q[:,j,None])) @ current/radius


def _apply(d, inputs, stats, gate_index, sensor_stats):
    x, mask, panel = inputs
    q = np.asarray(d["q"], dtype=np.float64)
    valid = np.asarray(d["w"]) > 0
    if q.shape != valid.shape+(2,) or len(q) != len(x) or not np.isfinite(q[valid]).all():
        raise ValueError("invalid query positions")
    out = np.zeros((*valid.shape, 65), dtype=np.float64)
    mu, scale = stats
    if panel is not None:
        pos, raw = panel
        loc, sd = sensor_stats
        signal = np.clip((raw-loc)/sd, -8., 8.)
    for i, keep in enumerate(valid):
        if not keep.any():
            continue
        r = q[i, keep]
        obj = x[i, mask[i]]
        xy, raw = obj[:, :2], obj[:, 2:]
        values = np.clip((raw-mu)/scale, -8., 8.)
        h = np.zeros((len(r), 65), dtype=np.float64)
        _geometry(r, h)
        if _interior_line(xy):
            _sequence(xy, values, r, h)
        else:
            gate = None if gate_index is None else np.clip(2.*raw[:, gate_index]-1., -1., 1.)
            _spatial(xy, values, gate, r, h)
        if panel is not None:
            _sensors(pos[i], signal[i], r, h)
        out[i, keep] = h
    return out


def design(s, z, sites):
    """Return two float64 arrays with shape (objects, query points, 65).

    Columns 0:10 contain the intercept and centered spatial monomials,
    10:15 geometry or memory scales, 15:57 seven blocks of driver responses
    and 57:65 optional sensor responses. Padded positions are all zero.
    No support or query field labels are used. Uniform sensor indices
    follow the shared observation protocol from driver_basis.
    """
    if not isinstance(sites, (int, np.integer)) or sites < 0:
        raise ValueError("invalid sensor count")
    a, b = _inputs(s, sites), _inputs(z, sites)
    if not len(a[0]) or (a[2] is None) != (b[2] is None):
        raise ValueError("missing support or inconsistent observation panels")
    observed = a[0][a[1]][:, 2:]
    stats = _stats(observed)
    idx = _partition(observed)
    sensors = None if a[2] is None else _stats(a[2][1].ravel())
    return (_apply(s, a, stats, idx, sensors), _apply(z, b, stats, idx, sensors))
