"""Development-informed analytic controls using the 72 shared covariance laws.

All coefficients and spatial scales are fixed. Their choice used train and
validation diagnostics from the three familiar systems. Use as a strong
control, not as a method blind to those families during development. No
task ID, target data, or statistics of other queries enter inference.
"""
from functools import lru_cache
import numpy as np

from candidate import physics
from evolve import panel


ARMS = ("SpectralProbe", "SpectralPrior", "SpectralFlat")
SITES = tuple(np.argwhere(panel.MASK).ravel())


@lru_cache(maxsize=1)
def _folds():
    # For a precision P projected off constants, withheld residuals are
    # (P_HH)^(-1) (P z)_H. Withhold all five times of each excluded site.
    _, precision, _ = physics._maps(SITES)
    folds = []
    for n in range(5):
        hold = np.arange(75) % 5 == n
        block = precision[:, hold][:, :, hold]
        folds.append(precision[:, :, hold] @ np.linalg.inv(block))
    return np.concatenate(folds, axis=2)


def _reweight(z, weights):
    # Each batch element is an independent five-fold validation problem.
    r = (z @ _folds()).transpose(1, 0, 2)
    r = r.reshape(len(z), 72, 5, 5, 3)
    # Axes after reshape are sample, law, fold, time, sensor.
    dr = np.diff(r, axis=3)
    dz = np.diff(z.reshape(-1, 5, 15), axis=1)
    a = (r*r).mean((2, 3, 4)) + .05*(z*z).mean(1, keepdims=True)
    b = (dr*dr).mean((2, 3, 4)) + .05*(dz*dz).mean((1, 2))[:, None]
    w = weights / np.sqrt(a.clip(1.e-15)*b.clip(1.e-15))
    return w/w.sum(1, keepdims=True)


def _correction(z, w):
    """Local maps for isotropic dispersion and oriented column transport.

    The outer ring partially observes temporal curvature. Project it on
    two neighboring radial shells with opposite signs. In the stretched
    models also allow signed transport proportional to local anomaly. The
    latter encodes a polarity convention and is not sign-equivariant.
    """
    x = z.reshape(-1, 5, 15)
    sites = np.asarray(SITES).reshape(15, 2)
    patch = np.indices((10, 10)).reshape(2, -1).T + 5
    h = patch[None]-sites[:, None]
    radius = np.linalg.norm(h, axis=-1)
    def kernel(r, center, width):
        return np.exp(-.5*((r-center)/width)**2)

    u = x[:, -1]
    vel = np.diff(x, axis=1)
    dv = vel[:, -1]
    acc = np.diff(vel, axis=1)
    level = z.std(1, keepdims=True).clip(1.e-12)
    activity = vel.std((1, 2))[:, None]/level

    wave = w[:, 32:48].sum(1, keepdims=True)
    near = kernel(radius, 1., .39)
    surround = near-kernel(radius, 2., .40)
    rise = .08*(u-x[:, 0])+.04*u
    mid = wave*(rise @ kernel(radius, 1., .60))
    change = wave*(.05*((acc[:, -1]+2*acc[:, 0]) @ surround)
                   -.15*activity.clip(.08, .45)*(x.mean(1) @ near))
    # Marginalize over the two possible long axes, keeping their signs.
    for axis, modes in ((1, slice(48, 60)), (0, slice(60, 72))):
        mass = w[:, modes].sum(1, keepdims=True)
        r = np.abs(h[:, :, axis])
        sign = np.sign(h[:, :, axis])
        transverse = kernel(h[:, :, 1-axis], 0., .6)
        column = kernel(r, 1., 1.2)*transverse
        head = kernel(r, 1., .61)*transverse
        wake = kernel(r, 2., .65)*transverse
        mid += mass*((.15*u+.10*dv) @ column
                     + .05*((u*u/level-level) @ (column*sign))
                     + .35*np.median(z, axis=1, keepdims=True))
        change += mass*(.08*((u*dv/level) @ (sign*head))
                        - .08*activity.clip(.10, .75)*(u @ column)
                        + acc[:, -1] @ (.06*wake+.05*head))
    return mid, change


def _action(z, weights, paths, offset, local):
    est = np.einsum("nl,nltp->ntp", weights, paths)
    fast = weights[:, :32].sum(1, keepdims=True)
    elongated = weights[:, 48:].sum(1, keepdims=True)
    mid = est.mean(1)
    avg = mid.mean(1, keepdims=True)
    mid = avg+(mid-avg)*(.84+.10*fast-.15*elongated)+offset
    diff = (est[:, 1]-est[:, 0])*(.70+.26*fast+.23*elongated)
    if local:
        dm, dd = _correction(z, weights)
        mid += dm
        diff += dd
    return np.stack((mid-.5*diff, mid+.5*diff), axis=1)


def predict(q):
    """Return physical-control outputs in the input normalization.

    SpectralPrior removes the held-out sensor reweighting. SpectralFlat
    removes the local innovation maps while retaining that reweighting.
    """
    q = np.asarray(q)
    if q.ndim != 4 or not len(q) or q.shape[1:] != (5, 20, 20):
        raise ValueError("expected nonempty [n,5,20,20]")
    z = q[:, :, panel.MASK].reshape(len(q), 75).astype(float)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite exterior measurements")
    offset = z.mean(1, keepdims=True)
    z -= offset
    maps, precision, det = physics._maps(SITES)
    energy = np.einsum("lij,ij->il", z @ precision, z)/74.
    log = -.25*(det+74*np.log(energy.clip(1.e-15)))
    prior = np.exp(log-log.max(1, keepdims=True))
    prior /= prior.sum(1, keepdims=True)
    posterior = _reweight(z, prior)
    paths = (z @ maps).transpose(1, 0, 2).reshape(len(z), 72, 2, 100)
    return dict(SpectralProbe=_action(z, posterior, paths, offset, True),
                SpectralPrior=_action(z, prior, paths, offset, True),
                SpectralFlat=_action(z, posterior, paths, offset, False))
