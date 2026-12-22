"""Learn per-history propagation from increments on the measured exterior.

This is a finite family of hypotheses in index units, not an identified PDE.
Condition on differences within each station so that a fixed boundary profile
need not be extrapolated to the center. A recent-frame forecast with and
without the entire target station estimates how well temporal regularity
transfers in space. The forecasts and their mixture weights only see the
corresponding earlier increments. Diagnostics are proxies for the center,
not independent observations of center error.
"""
from functools import lru_cache

import numpy as np

from . import menu


FAMILIES = ("wave", "sweep", "drift", "standing")
# (family, speed, spatial correlation length, signed drift axis)
SPECS = (
    [(0, s, l, 0, 0) for s in (.12, .16, .19, .24, .36, .64)
     for l in (.52, .87, 1.4)]
    + [(1, s, l, 0, 0) for s in (.26, .58, 1.05) for l in (.64, 1.25)]
    + [(2, s, 1., i, j) for s in (.25, .58, 1.05)
       for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    + [(3, 0., l, 0, 0) for l in (1., 4., 10.)]
)
FAMILY, SPEED, LENGTH, ROW, COL = np.asarray(SPECS).T
GROUPS = np.eye(4)[FAMILY.astype(int)]
PRIOR = -np.log(GROUPS @ GROUPS.sum(0))
DEST = np.array([(t, 0, r, c) for t in (9, 10) for r, c in menu.CENTER])
FEATURES = ("pilot_delta", "curvature", "lag1", "lag2", "speed", "speed_sd",
            "drift_row", "drift_col", *FAMILIES, "concentration", "spatial_skill",
            "temporal_skill", "spatial_cosine", "shrinkage", "reduction",
            "spread", "signal")
PROPOSALS = ("shrunk", "mixture", *FAMILIES)


@lru_cache(maxsize=1)
def _geometry():
    """Cache pairwise covariances over distinct coordinates, never readings."""
    raw = np.vstack((menu.PLANS.reshape(-1, 4), DEST))
    u, mapping = np.unique(raw, axis=0, return_inverse=True)
    mapping = mapping.ravel()
    # Use unique (time,row,column) differences to share radial quadrature.
    a, b = np.triu_indices(len(u))
    points = u[:, [0, 2, 3]]
    delta, index = np.unique(points[a] - points[b], axis=0, return_inverse=True)
    index = index.ravel()
    t, x, y = delta.T.astype(float)
    c, d = u[a, 1], u[b, 1]
    # Integrate the longitudinal wave kernel along discrete characteristics.
    # A Gaussian spectrum on each line gives an analytic radial integral.
    angles = 2*np.pi*np.arange(96)/96
    dr, dc = np.cos(angles), np.sin(angles)
    h = np.array([np.ones_like(dr), np.sqrt(2)*dr, np.sqrt(2)*dc])
    direction = (h[:, None]*h[None]).reshape(9, -1).T / len(dr)
    distance = x[:, None]*dr + y[:, None]*dc
    grams = np.empty((len(SPECS), len(u), len(u)))
    for k, (family, speed, length, i, j) in enumerate(SPECS):
        if family == 0:
            rays = (distance - speed*t[:, None])/length
            values = np.exp(-.5*rays*rays) @ direction
            # Unknown medium and unresolved velocities.
            values *= np.exp(-.5*(speed*t[:, None]/5.)**2)
            g = values[index, 3*c+d] * np.where(c == d, 1., .72)
        elif family == 1:
            # Symmetric sweeping along columns. Row and column index units
            # need not correspond to equal physical distances.
            along = sum(np.exp(-.5*((y + sign*speed*t)/length)**2)
                        for sign in (-1., 1.))*.5
            val = along*np.exp(-.5*((x/.45)**2 + (.15*t)**2))
            coupling = np.array([[1., 0., .42], [0., 1., 0.], [.42, 0., 1.]])
            g = val[index]*coupling[c, d]
        elif family == 2:
            phase = (x*i+y*j-speed*t)/length
            val = np.exp(-.5*(phase**2+((x*j-y*i)/.77)**2+(.19*t)**2))
            g = val[index]*(c == d)
        else:
            val = np.exp(-.5*((x*x+y*y)/length**2 + (.32*t)**2))
            g = val[index]*np.cos(.29*t[index])*(c == d)
        grams[k, a, b] = g
        grams[k, b, a] = g
    return grams, mapping[:-32].reshape(-1, 75), mapping[-32:]


def _fit(gram, cov, indices):
    sub = gram[:, indices][:, :, indices]
    precision = np.linalg.inv(sub)
    gain = precision @ cov[:, indices]
    return indices, precision, np.linalg.slogdet(sub)[1], gain


@lru_cache(maxsize=55)
def _maps(k):
    plan = menu.FIRST if k == -1 else menu.PLANS[k]
    grams, ids, target = _geometry()
    loc = ids[max(0, k), :len(plan)]
    # Four successive differences per site. The additional block is
    # ordered chronologically even for a sparse, distant past.
    left, right = np.arange(40), np.arange(10, 50)
    if len(plan) == 75:
        left, right = np.r_[left, 50:70], np.r_[right, 55:75]
    if not np.array_equal(plan[left, 1:], plan[right, 1:]):
        raise ValueError("inconsistent stations")
    p, q = np.r_[loc[left], target[:16]], np.r_[loc[right], target[16:]]
    diff = (grams[:, q[:, None], q] + grams[:, p[:, None], p]
            - grams[:, q[:, None], p] - grams[:, p[:, None], q])
    unit = diff[:, -1, -1]
    noise = np.where(FAMILY == 0, .025, .09)
    gram = diff[:, :-16, :-16] + (unit*noise)[:, None, None]*np.eye(len(left))
    cross = diff[:, :-16, -16:]
    full = _fit(gram, cross, np.arange(len(left)))
    reduction = (full[-1]*cross).sum(1).mean(1)/unit
    # Forward-origin forecasts. The target difference 8-7 imitates 10-9.
    old = plan[right, 0] <= 6
    recent = gram[:, :, 30:40]
    temporal = _fit(gram, recent, np.flatnonzero(old))
    spatial = []
    for j, site in enumerate(menu.PILOT):
        other = np.any(plan[right, 2:] != site, axis=1)
        spatial.append(_fit(gram, recent[:, :, j:j+1], np.flatnonzero(old & other)))
    return left, right, full, reduction, temporal, spatial


def _softmax(scores):
    w = np.exp(scores-scores.max(1, keepdims=True))
    return w/w.sum(1, keepdims=True)


def _conditional(dx, fit, sensors=None):
    ids, precision, logdet, gain = fit
    z = dx[:, ids]
    # Input fields have independent normalization. Cancel these scales for
    # the pseudo-forecasts using only increments retained by each split.
    # Reapply the scalar scale so residuals are in the caller's units.
    scale = 1.
    if sensors is not None:
        fields, lags = (v[ids] for v in sensors)
        for c in np.unique(fields):
            mask = fields == c
            rms = _rms(z[:, mask]/lags[mask])
            z[:, mask] /= np.where(rms > 0, rms, 1.)[:, None]
            if c == 0:
                scale = rms[:, None, None]
    e = np.einsum("kni,ni->nk", z @ precision, z)/len(ids)
    # Marginalize one unknown scale. Temper the likelihood to account for
    # unrepresented temporal correlations and station heterogeneity.
    logits = PRIOR - .29*(logdet + len(ids)*np.log(e.clip(1.e-14)))
    return (z @ gain).transpose(1, 0, 2)*scale, logits


def _rms(z):
    return np.sqrt(np.mean(z*z, axis=1))


def _cos(u, v):
    return np.mean(u*v, axis=1)/(_rms(u)*_rms(v)).clip(1.e-14)


def _run(x, k):
    left, right, full, reduction, temporal, spatial = _maps(k)
    plan = menu.FIRST if k == -1 else menu.PLANS[k]
    sensors = plan[right, 1], plan[right, 0]-plan[left, 0]
    dx = x[:, right]-x[:, left]
    target = dx[:, 30:40]
    candidates, logits = _conditional(dx, full)
    time, ltime = _conditional(dx, temporal, sensors)
    earlier = np.einsum("nk,nki->ni", _softmax(ltime), time)
    withheld = []
    for fit in spatial:
        z, score = _conditional(dx, fit, sensors)
        withheld.append(np.sum(_softmax(score)*z[:, :, 0], 1))
    withheld = np.stack(withheld, axis=1)
    # Recent pilot increments provide unlabeled out-of-time evidence.
    scale = np.mean(target**2, 1) + .05*np.mean(dx[:, :40]**2, 1) + 1.e-12
    cost = np.mean((time-target[:, None])**2, axis=2)
    logits -= 2.*np.log1p(cost/scale[:, None])
    w = _softmax(logits)
    mix = np.einsum("nk,nki->ni", w, candidates)
    families = []
    for j in range(4):
        use = FAMILY == j
        families.append(np.einsum("nk,nki->ni", _softmax(logits[:, use]),
                                  candidates[:, use]))
    # Estimate incremental skill rather than forecast accuracy of levels.
    def skill(pred):
        return (np.mean((2*target-pred)*pred, axis=1)/scale).clip(-2., 1.)
    space_score = skill(withheld)
    time_score = skill(earlier)
    alignment = _cos(withheld, target)
    # Discount uncertain directions. A nonzero floor leaves a proposal
    # available for learned calibration even if spatial imitation fails.
    spread2 = np.sum(w*np.mean((candidates-mix[:, None])**2, 2), 1)
    signal = _rms(mix)
    agreement = signal**2/(signal**2 + .5*spread2 + 1.e-14)
    shrink = (.35 + .65*((alignment+.2)/.75).clip(0, 1)) * np.sqrt(agreement)
    p = np.stack([mix*shrink[:, None], mix, *families], axis=2)
    delta = dx[:, :40]
    rms = _rms(delta)
    speed = w @ SPEED
    f = np.column_stack((
        rms, _rms(delta[:, 10:]-delta[:, :-10])/rms.clip(1.e-10),
        _cos(delta[:, 10:], delta[:, :-10]), _cos(delta[:, 20:], delta[:, :-20]),
        speed, np.sqrt((w @ (SPEED**2)-speed**2).clip(0)),
        w @ (SPEED*ROW), w @ (SPEED*COL), w @ GROUPS,
        np.sum(w*w, axis=1), space_score, time_score, alignment,
        shrink, w @ reduction, np.sqrt(spread2), signal))
    return p, f


def predict(x, ids=None):
    """Map [N,50] pilot or [N,75] normalized readings to ([N,16,6], [N,20]).

    The second argument is a vector of plan indices for complete histories.
    All outputs are per-query, in the input scalar units for the predictions.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != (50 if ids is None else 75) or not np.isfinite(x).all():
        raise ValueError("expected finite normalized histories")
    if ids is None:
        ids = np.full(len(x), -1)
    else:
        ids = np.asarray(ids)
        if (ids.shape != (len(x),) or ids.dtype.kind not in "iu"
                or np.any(ids < 0) or np.any(ids >= len(menu.PLANS))):
            raise ValueError("invalid plan")
    p = np.empty((len(x), 16, len(PROPOSALS)))
    f = np.empty((len(x), len(FEATURES)))
    for k in np.unique(ids):
        rows = ids == k
        p[rows], f[rows] = _run(x[rows], int(k))
    if not np.isfinite(p).all() or not np.isfinite(f).all():
        raise ValueError("nonfinite proposal")
    return p, f
