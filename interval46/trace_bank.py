"""The two unchanged functions from latent.bank required by Trace.

Bundled without the unrelated field-layout and training dependencies.
"""
import numpy as np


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
