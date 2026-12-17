"""Poisson ambiguity with an unknown, variable interior source on [0,1]^2.

Run from research423 with python -B -m fieldcv.shadow_source

The observations are the complete boundary value and outward normal
derivative, plus the entire lower half field. Even an exact solver cannot
identify the upper half if both sources are admissible and unobserved.
The construction does not apply to a known fixed source. The extra sensor
distinguishes this pair only, without identifying arbitrary unknown sources.
"""
import json
import numpy as np
from scipy.special import expn


CENTER = (.5, .75)
RADIUS = .2


def fields(x, y, sign):
    """Return u, f = -Laplacian(u), du/dx and du/dy, with sign in {-1, 1}."""
    if sign not in (-1, 1):
        raise ValueError("expected sign -1 or +1")
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    a, b = x*(1.-x), y*(1.-y)
    dx, dy = x-CENTER[0], y-CENTER[1]
    t = (dx*dx+dy*dy)/RADIUS**2
    # The signed C-infinity bump is exp(1-1/(1-t)) for t < 1 and zero
    # elsewhere. All derivatives vanish on the circle t = 1.
    inside = t < 1.
    inv = 1./np.where(inside, 1.-t, 1.)
    bump = np.where(inside, sign*np.exp(1.-inv), 0.)
    # In two dimensions Delta b(t) = 4 (b'(t) + t b''(t)) / R^2.
    lap = 4.*bump*inv**4*(t*t+t-1.)/RADIUS**2
    grad = -2.*bump*inv**2/RADIUS**2
    return (16.*a*b + bump, 32.*(a+b) - lap,
            16.*(1.-2.*x)*b + grad*dx, 16.*(1.-2.*y)*a + grad*dy)


def boundary(t, sign):
    """Values and outward normal derivatives on left, right, bottom and top."""
    zero = np.zeros_like(t)
    one = np.ones_like(t)
    u, _, ux, uy = fields(np.stack((zero, one, t, t)), np.stack((t, t, zero, one)), sign)
    return np.stack((u, np.stack((-ux[0], ux[1], -uy[2], uy[3]))))


def bound():
    """Exact worst-case RMSE floor on the upper half for this source pair.

    The triangle inequality gives half the distance between the two fields.
    Their midpoint attains this error for each. Integrate the squared bump
    in polar coordinates, with t=r^2/R^2 and s=1/(1-t), then divide by the
    upper half area. The resulting radial integral is e^2 E_2(2).
    """
    return float(np.sqrt(2.*np.pi*RADIUS**2*np.exp(2.)*expn(2, 2.)))


def identify(reading):
    """Nearest center reading for these two candidates, assuming no tie."""
    mid = .5 * sum(fields(*CENTER, sign)[0] for sign in (-1, 1))
    if not np.isfinite(reading) or reading == mid:
        raise ValueError("ambiguous or nonfinite measurement")
    return 1 if reading > mid else -1


def report():
    t = np.linspace(0., 1., 257)
    trace_gap = np.abs(boundary(t, 1)-boundary(t, -1)).max(axis=(1, 2))
    lower = [fields(t[None, :], t[:, None]/2., sign)[0] for sign in (-1, 1)]
    minus, plus = (fields(*CENTER, sign) for sign in (-1, 1))
    errors = [abs(sign-identify(candidate[0]))*bound()
              for sign, candidate in ((-1, minus), (1, plus))]
    return dict(scope="two admissible unknown sources, noiseless measurements",
                boundary_value_max_gap=float(trace_gap[0]),
                boundary_normal_max_gap=float(trace_gap[1]),
                lower_half_max_gap=float(np.max(np.abs(lower[0]-lower[1]))),
                source_gap_at_center=float(abs(plus[1]-minus[1])),
                upper_half_minimax_rmse=bound(),
                sensor_xy=CENTER, sensor_minus=float(minus[0]), sensor_plus=float(plus[0]),
                sensor_gap=float(plus[0]-minus[0]),
                two_candidate_rmse_after_sensor=max(errors))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
