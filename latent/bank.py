"""Condition a mixture of latent traveling modes on a single exterior history.

All systems use the same law bank. Spatial scales and speed ranges reflect
development data from the benchmark families. This is a fixed analytic
prior, with no supervised fitting or per-task selection. Neither direction
nor a transport coefficient is assumed to be individually identifiable.
"""
from functools import lru_cache

import numpy as np
from evolve import panel


def _laws(delta):
    x, y, t = delta
    # A circular oscillator in each conjugate wave pair gives a real field.
    # Low periodic modes, with unresolved scales absorbed into the nugget.
    i, j = np.mgrid[-4:5, -4:5]
    k = np.hypot(i, j).ravel()
    a = ((i > 0) | ((i == 0) & (j > 0))).ravel()
    phase = np.cos(np.pi / 10 * (x[:, None] * i.ravel()[a] + y[:, None] * j.ravel()[a]))
    k = k[a]
    for speed in (1.5, 2.5, 3.5, 4.25, 5., 5.75, 6.5, 7.5, 9.):
        for exponent in (3., 5.):
            wt = k**-exponent
            osc = np.cos(np.pi / 10 * speed * t[:, None] * k)
            decay = np.exp(-.068 * np.abs(t[:, None]) * k)
            yield (phase * osc * decay) @ (wt/wt.sum()), .045, False

    # Spatially broadband oscillators with an uncertain radial wave speed.
    # The time envelope marginalizes a Gaussian frequency offset per mode.
    radius = np.linspace(.08, 5., 40)
    angles = np.arange(20)*np.pi/20
    dist = np.hypot(x, y)
    wave = np.stack([np.cos(dist[:, None]*np.cos(angles)*r).mean(1) for r in radius], 1)
    for speed in (.14, .16, .18, .20):
        for exp in (.9, 1.45):
            wt = radius/(.22+radius**2)**exp * np.exp(-.11*radius**2)
            wt /= wt.sum()
            f = speed * t[:, None] * radius
            yield (wave * np.cos(f) * np.exp(-.05*f*f)) @ wt, 2.e-5, False

    # Anisotropic hidden states. Slow rolls, broad gradients and narrow,
    # advecting disturbances occupy different temporal frequency bands.
    for u, v in ((x, y), (y, x)):
        roll = .5*(np.cos(np.pi*u/5)+np.cos(3*np.pi*u/10))
        for vel in (0., -.38, .38):
            for tau in (.32, .68, 1.19):
                d = v - vel*t
                broad = np.exp(-.5*((u/1.05)**2+(v/2.8)**2+(.13*t)**2))
                slow = roll*np.exp(-.5*((v/8.)**2+(.09*t)**2))
                pulse = np.exp(-.5*((u/.45)**2 + (d/1.14)**2 + (tau*t)**2))
                tail = np.exp(-.5*((u/.27)**2 + (d/.62)**2 + (1.9*tau*t)**2))
                yield .36*broad+.20*slow+.36*pulse+.08*tail, .004, vel != 0.


def _condition(k, c):
    # Restricted likelihood removes an unknown constant offset. No fit
    # uses labels, including those for the next two response frames.
    inv = np.linalg.inv(k)
    u = inv.sum(0)
    r = inv-np.outer(u, u)/u.sum()
    gain = r@c + u[:, None]/u.sum()
    det = np.linalg.slogdet(k)[1] + np.log(u.sum())
    return gain, r, det


@lru_cache(maxsize=2)
def _bank(sites):
    xy = np.array(sites).reshape(15, 2)
    patch = np.indices((10, 10)).reshape(2, -1).T + 5
    obs = np.column_stack((np.tile(xy, (5, 1)), np.repeat(np.arange(-4, 1), 15)))
    dst = np.column_stack((np.tile(patch, (2, 1)), np.repeat([1, 2], 100)))
    delta = obs[:, None] - np.vstack((obs, dst))
    pairs, rev = np.unique(delta.reshape(-1, 3), axis=0, return_inverse=True)
    out = []
    for values, noise, directed in _laws(pairs.T.astype(float)):
        full = values[rev].reshape(75, 275)
        k = full[:, :75] + noise*np.eye(75)
        c = full[:, 75:]
        gain, r, det = _condition(k, c)
        # Marginal predictive variances and the same-site lag covariance.
        var = 1.+noise + (gain*(k@gain-2*c)).sum(0)
        cross = values[((pairs == [0, 0, 1]).all(1))][0]
        lag = cross + (gain[:, :100]*(k@gain[:, 100:]-c[:, 100:])
                       - c[:, :100]*gain[:, 100:]).sum(0)
        # Two-step fixed-origin imitation of the downstream task.
        probe, _, _ = _condition(k[:45, :45], k[:45, 45:])
        out.append((gain, r, det, var, lag, probe, directed))
    return tuple(np.stack(v) for v in zip(*out))


def predict(q, mode="full"):
    """Predict two interior fields and marginal error variances.

    Variances use posterior squared error around the reported action, so
    they include displacement from the mixture mean when shrinkage is on.
    trace_rmse describes posterior-weighted risk on frames 4 and 5. Those
    frames inform the weights, so this is an in-sample diagnostic only.
    no_direction removes signed drift laws, not all oscillatory modes.
    """
    if mode not in ("full", "no_trace", "no_direction", "no_shrink"):
        raise ValueError(mode)
    x = np.asarray(q)
    if x.ndim != 4 or not len(x) or x.shape[1:] != (5, 20, 20):
        raise ValueError("expected [N,5,20,20]")
    z = x[:, :, panel.MASK].astype(float).reshape(len(x), 75)
    shift = z.mean(1, keepdims=True)
    z -= shift
    if not np.isfinite(z).all():
        raise ValueError("nonfinite trace")
    m, p, det, var, lag, probe, directed = _bank(tuple(np.argwhere(panel.MASK).ravel()))
    e = np.einsum("lij,ij->il", z@p, z)/74
    e = e.clip(1.e-15)
    evidence = -.5*(det + 74*np.log(e))
    residual = (z[:, :45]@probe - z[:, 45:]).transpose(1, 0, 2)
    risk = np.mean(residual**2, axis=2)
    logits = .38*evidence
    if mode != "no_trace":
        logits -= 3.*np.log(risk + .02*np.mean(z*z, axis=1, keepdims=True) + 1.e-15)
    if mode == "no_direction":
        logits[:, directed] = -np.inf
    w = np.exp(logits-logits.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    raw = (z@m).transpose(1, 0, 2).reshape(len(z), len(m), 2, 100)
    mean = np.einsum("il,ilkj->ikj", w, raw)
    scale = e*74./72.
    within = ((w*scale)@var).reshape(mean.shape)
    delta = raw[:, :, 1]-raw[:, :, 0]
    d = mean[:, 1]-mean[:, 0]
    dv = (w*scale)@(var[:, :100]+var[:, 100:]-2*lag)
    spread = np.einsum("il,ilj->ij", w, (delta-d[:, None])**2)
    # Direction disagreement suppresses motion while preserving the common
    # state. Retain the posterior expected squared error about this action.
    if mode != "no_shrink":
        signal = np.mean(d*d, axis=1, keepdims=True)
        alpha = signal/(signal + .42*np.mean(spread, axis=1, keepdims=True) + 1.e-15)
        # Rapid and temporally aliased signals need a large independent
        # increment. Scale slow innovations by trace contrast.
        contrast = np.mean(np.diff(z.reshape(len(z), 5, 15), axis=1)**2, axis=(1, 2))
        level = np.mean(z*z, axis=1)
        fast = np.clip((contrast/(level+1.e-15)-.50)/.65, 0., 1.)[:, None]
        alpha = alpha*(.52+.48*fast)
        avg = mean.mean(1)
        mean -= (.18*(1.-fast)*(avg-avg.mean(1, keepdims=True)))[:, None]
        correction = .5*(1.-alpha)*d
        mean[:, 0] += correction
        mean[:, 1] -= correction
    variance = within + np.einsum("il,ilkj->ikj", w, (raw-mean[:, None])**2)
    info = dict(entropy=-np.sum(w*np.log(w.clip(1.e-30)), axis=1),
                trace_rmse=np.sqrt((risk*w).sum(1)),
                change_variance=(dv+spread).clip(0), weights=w)
    return mean+shift[:, :, None], variance.clip(0), info
