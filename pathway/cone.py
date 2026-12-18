"""Analytic propagation control using the SpectralProbe covariance mixture.

Shape parameters and coefficients were informed by training and validation
diagnostics for the three familiar systems. This is a development-informed
control with no fitted neural weights. At inference it only uses the 75
scalars of the current query. The shell model is a geometric hypothesis,
without claims of exact causal support or a known velocity.
"""
from functools import lru_cache

import numpy as np

from candidate import physics
from evolve import panel
from subspace import physical


ARMS = ("Cone", "ConeLocal", "ConeGlobal")


@lru_cache(maxsize=1)
def _geometry():
    sites = np.asarray(physical.SITES).reshape(15, 2)
    targets = np.indices((10, 10)).reshape(2, -1).T+5
    h = targets[None] - sites[:, None]
    radius = np.linalg.norm(h, axis=-1)

    def window(r, center, width):
        return np.exp(-.5*((r-center)/width)**2)

    # Local innovations decay away from the closest observed site.
    local = np.exp(-(np.maximum(radius.min(0)-1.5, 0.)/1.45)**4)
    # Opposite phases on a broad shell and its second spatial harmonic.
    ring = window(radius, 4.2, 1.2)-.5*window(radius, 8.4, 1.8)
    # Signed longitudinal moment and lagged pulses at 1.75 cells/frame.
    pulses = []
    for axis in (1, 0):
        u = h[:, :, axis]
        transverse = window(h[:, :, 1-axis], 0., .65)
        heads = [window(abs(u), 1.75*lag, 1.35)*transverse for lag in (2, 3)]
        direction = np.sign(u)*.5*(heads[0]+heads[1])
        pulses.append((direction, *heads))
    return local, ring, tuple(pulses)


def _motion(z, w, original):
    local, ring, pulses = _geometry()
    x = z.reshape(-1, 5, 15)
    innovation = np.diff(x, axis=1)
    level = z.std(1, keepdims=True).clip(1.e-12)
    activity = innovation.std((1, 2))[:, None]/level
    # The background oscillator block retains its full-range prediction.
    fast = w[:, :32].sum(1, keepdims=True)
    limited = (fast+(1.-fast)*local)*original
    dispersive = w[:, 32:48].sum(1, keepdims=True)
    remote = -.012*dispersive*activity*(x.mean(1)@ring)
    # The quadratic term assumes a sign convention for advected anomalies.
    flux = x[:, -1]*innovation[:, -1]/level
    for i, (direction, recent, earlier) in enumerate(pulses):
        mass = w[:, 48+12*i:60+12*i].sum(1, keepdims=True)
        delayed = innovation[:, -1]@recent + innovation[:, -2]@earlier
        remote += mass*(.08*(flux@direction)+.06*delayed)
    return limited+(1.-local)*remote, limited, original+remote


def predict(q):
    """All arms share the same two-frame midpoint and likelihood.

    ConeLocal removes the remote term. ConeGlobal removes both spatial
    tapers and adds the remote term directly to SpectralProbe motion.
    """
    q = np.asarray(q)
    if q.ndim != 4 or not len(q) or q.shape[1:] != (5, 20, 20):
        raise ValueError("expected nonempty [n,5,20,20]")
    z = q[:, :, panel.MASK].reshape(len(q), 75).astype(float)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite exterior measurements")
    offset = z.mean(1, keepdims=True)
    z -= offset
    maps, precision, det = physics._maps(physical.SITES)
    energy = np.einsum("lij,ij->il", z@precision, z)/74.
    log = -.25*(det+74*np.log(energy.clip(1.e-15)))
    w = np.exp(log-log.max(1, keepdims=True))
    w = physical._reweight(z, w/w.sum(1, keepdims=True))
    paths = (z@maps).transpose(1, 0, 2).reshape(len(z), 72, 2, 100)
    initial = physical._action(z, w, paths, offset, True)
    midpoint = initial.mean(1)
    changes = _motion(z, w, initial[:, 1]-initial[:, 0])
    return {arm: np.stack((midpoint-.5*v, midpoint+.5*v), axis=1)
            for arm, v in zip(ARMS, changes)}
