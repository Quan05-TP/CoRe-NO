"""A development-informed analytic return-flow control for 75 readings.

Traces choose among hypothesized shell scales and directed pulse speeds.
We test a return-flow hypothesis: the interior favors the direction opposite
to the one most consistent with the exterior. This choice, the polarity
convention and kernel shapes used train/validation diagnostics on familiar
systems. Exterior agreement and proposal coherence are heuristics, not a
proof of identifiability, causal support or a calibrated uncertainty bound.
"""
from functools import lru_cache
import numpy as np

from candidate import physics
from evolve import panel
from subspace import physical
from pathway import cone

ARMS = ("PhaseDrift", "DriftFlat", "DriftReverse")


@lru_cache(maxsize=1)
def _kernels():
    sites = np.asarray(physical.SITES).reshape(15, 2)
    targets = np.indices((10, 10)).reshape(2, -1).T + 5
    h = np.vstack((sites, targets))[None] - sites[:, None]
    radius = np.linalg.norm(h, axis=-1)

    def window(r, center, width):
        return np.exp(-.5*((r-center)/width)**2) * (radius > 0.)

    rings = []
    for scale in (3.6, 4.2, 4.8):
        rings.append(.5*window(radius, 2*scale, 1.8)-window(radius, scale, 1.2))
    pulses = []
    for axis in (1, 0):
        u = h[:, :, axis]
        transverse = window(h[:, :, 1-axis], 0., .65)
        for speed in (1.35, 1.75, 2.15):
            for direction in (1, -1):
                heads = tuple(window(direction*u, speed*lag, 1.35)*transverse
                              for lag in (2, 3))
                pulses.append((direction, *heads))
    return rings, pulses


def _fit(pred, obs):
    a = pred.reshape(len(pred), -1)
    b = obs.reshape(len(obs), -1)
    return (a*b).sum(1, keepdims=True) / (
        np.linalg.norm(a, axis=1, keepdims=True) *
        np.linalg.norm(b, axis=1, keepdims=True)).clip(min=1.e-15)


def _pool(proposals, scores, temp, damp, *, directed):
    a = np.stack(proposals, axis=1)
    s = np.stack(scores, axis=1)
    w = np.exp(temp*s)
    w /= w.sum(1, keepdims=True)

    def estimate(weights):
        mean = (weights*a).sum(1)
        amplitude = (weights*np.abs(a)).sum(1)
        coherence = np.abs(mean)/amplitude.clip(min=1.e-12)
        return (1.-damp*(1.-coherence))*mean

    flat = estimate(np.full_like(w, 1./a.shape[1]))
    if not directed:
        # Change the sign of the spatial phase profile, holding fit fixed.
        primary = estimate(w)
        return primary, flat, -primary
    # Within each speed, exchange the two directional scores for the
    # return-flow hypothesis. The reverse arm uses the observed direction.
    opposite = w.reshape(len(w), -1, 2)[:, :, ::-1].reshape(w.shape)
    return estimate(opposite), flat, estimate(w)


def _motions(z, w, original):
    rings, pulses = _kernels()
    local = cone._geometry()[0]
    x = z.reshape(-1, 5, 15)
    dx = np.diff(x, axis=1)
    level = z.std(1, keepdims=True).clip(1.e-12)
    activity = dx.std((1, 2))[:, None]/level
    fast = w[:, :32].sum(1, keepdims=True)
    limited = (fast+(1.-fast)*local)*original

    # Score each shell against increments at the other sites. The kernel
    # diagonal is zero. Subtract a causal mean excluding the destination,
    # canceling the global centering in the exterior fit.
    dispersive = w[:, 32:48].sum(1, keepdims=True)
    v = x[:, :-1]
    background = (v.sum(2, keepdims=True)-v).cumsum(1)
    background /= 14*np.arange(1, 5)[None, :, None]
    forecasts, scores = [], []
    for ring in rings:
        ext = v @ ring[:, :15] - background*ring[:, :15].sum(0)
        scores.append(_fit(ext, dx))
        forecasts.append(.02*activity*(x.mean(1) @ ring[:, 15:]))
    waves = _pool(forecasts, scores, 6., .4, directed=False)
    motions = [limited+(1.-local)*dispersive*u for u in waves]

    # Exterior validation predicts increments ending at t=3,4 from
    # other stations two or three steps earlier. At query time forecast
    # the increment ending at t=6. The odd flux is a local polarity prior.
    for i in range(2):
        mass = w[:, 48+12*i:60+12*i].sum(1, keepdims=True)
        forecasts, scores = [], []
        for direction, recent, earlier in pulses[6*i:6*i+6]:
            ext = dx[:, :2] @ recent[:, :15]
            ext[:, 1] += dx[:, 0] @ earlier[:, :15]
            scores.append(_fit(ext, dx[:, 2:]))
            delayed = dx[:, -1] @ recent[:, 15:] + dx[:, -2] @ earlier[:, 15:]
            flux = (x[:, -1]*dx[:, -1]/level) @ (.5*(recent+earlier)[:, 15:])
            forecasts.append(.15*delayed+.215*direction*flux)
        drifts = _pool(forecasts, scores, 2., .3, directed=True)
        for result, u in zip(motions, drifts):
            result += (1.-local)*mass*u
    return motions


def predict(q):
    """Return [batch, 2, 100] forecasts sharing the SpectralProbe midpoint.

    DriftFlat gives equal weight to candidates within each geometry.
    DriftReverse reverses the phase and direction transfer conventions.
    Neither changes the common 72-law posterior or the local taper.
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
    energy = np.einsum("lij,ij->il", z @ precision, z)/74.
    log = -.25*(det+74*np.log(energy.clip(1.e-15)))
    w = np.exp(log-log.max(1, keepdims=True))
    w = physical._reweight(z, w/w.sum(1, keepdims=True))
    paths = (z @ maps).transpose(1, 0, 2).reshape(len(z), 72, 2, 100)
    initial = physical._action(z, w, paths, offset, True)
    midpoint = initial.mean(1)
    changes = _motions(z, w, initial[:, 1]-initial[:, 0])
    return {arm: np.stack((midpoint-.5*u, midpoint+.5*u), axis=1)
            for arm, u in zip(ARMS, changes)}
