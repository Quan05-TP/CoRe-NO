"""Replay fixed-site H12 scalar controls on the H13 center-change endpoint.

Use one process per layout. The legacy analytic controls temporarily bind
a process-local layout. Run the synthetic checks with
python -B -m observatory.h13.legacy
"""
import numpy as np

from observatory import design, inputs
from observatory.h12 import prepare

PHYSICAL = ("Trace", "SpectralPrior", "SpectralProbe", "ConeLocal", "Cone")
TUNED = ("GP", "AKR", "Ridge", "DMD", "KRR")
NAMES = PHYSICAL + TUNED + ("Hold",)


def _read(x, sites):
    x = np.asarray(x)
    if x.ndim != 5 or x.shape[1:] != (9, 3, 20, 20) or not len(x):
        raise ValueError("expected nonempty [N,9,3,20,20]")
    # Read precisely 5 x 15 scalar values. Unselected values can be absent.
    readings = design.read(x[:, -5:, 0], sites)
    z, mu, sd = prepare.normalize(readings)
    return z.astype(float), mu, sd


def _delta(fields):
    return design._center(fields, len(fields))


def _select(arm, z, target, ids, valid, true_change, valid_scale):
    best, model = np.inf, None
    for _, fn, _ in inputs.controls._candidates(arm, z, target, ids):
        error = _delta(fn(valid)) * valid_scale - true_change
        loss = np.sqrt(np.mean(error**2, axis=1)).mean()
        if not np.isfinite(loss):
            raise FloatingPointError("nonfinite validation loss for " + arm)
        if loss < best:
            best, model = loss, fn
    if model is None:
        raise ValueError("no candidate for " + arm)
    return model


def run(sx, sy, vx, vy, x, sites):
    """Return physical y[1]-y[0] on the 4x4 center in row-major order.

    The source train and validation groups are the only label inputs.
    Source validation selects the minimum mean within-trajectory center
    change RMSE in physical units. Ties use the first H12 candidate.
    The 75 measurements are at the supplied fixed, sorted exterior sites.
    """
    sites = np.asarray(sites)
    ids = inputs.controls._sites(inputs.mask(sites))
    z, mean, sd = _read(sx, sites)
    valid, _, vs = _read(vx, sites)
    query, _, qs = _read(x, sites)
    target = inputs.controls._target(sy, len(z))
    target = ((target - mean) / sd).astype("f4").astype(float)
    true_change = _delta(inputs.controls._target(vy, len(valid)))
    with inputs.layout(sites):
        grid = prepare.grid(query, sites)
        physical = inputs.physical.predict(grid)
        physical.update(inputs.cone.predict(grid))
        physical["Trace"] = inputs.bank.predict(grid)[0]
    physical["SpectralProbe"] = physical["SpectralProbe"].astype("f4")
    result = {arm: _delta(physical[arm]) * qs[:, 0] for arm in PHYSICAL}
    for arm in TUNED:
        fn = _select(arm, z, target, ids, valid, true_change, vs[:, 0])
        result[arm] = _delta(fn(query)) * qs[:, 0]
    result["Hold"] = np.zeros((len(query), 16), dtype=float)
    for arm, value in result.items():
        if value.shape != (len(query), 16) or not np.isfinite(value).all():
            raise ValueError("invalid output for " + arm)
    return result


def _synthetic():
    from unittest.mock import patch
    rng = np.random.default_rng(20261222)
    sites = np.stack((np.full(15, 4), np.arange(15)), axis=1)
    x = rng.normal(size=(23, 9, 3, 20, 20))
    y = rng.normal(size=(20, 2, 100))
    y[:, 1, :] += np.arange(100)
    fields = np.zeros((2, 2, 100))
    fields[:, 1] = np.arange(100)
    expected = np.tile(np.arange(100).reshape(10, 10)[3:7, 3:7].ravel(), (2, 1))
    np.testing.assert_array_equal(_delta(fields), expected)

    def simulate(a):
        return run(a[:15], y[:15], a[15:20], y[15:20], a[20:], sites)

    reference = simulate(x)
    masked = np.full_like(x, np.nan)
    masked[:, -5:, 0, 4, :15] = x[:, -5:, 0, 4, :15]
    masked[20:] = 4.0 * masked[20:] + 3.0
    scaled = simulate(masked)
    if tuple(reference) != NAMES:
        raise AssertionError("unexpected controls")
    for arm in NAMES:
        np.testing.assert_allclose(scaled[arm], 4 * reference[arm], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(reference["Hold"], 0)

    # Candidate A misses a low-amplitude trajectory by two units.
    # B misses a high-amplitude one by ten units after rescaling.
    def a(_):
        return np.zeros_like(fields)

    def b(_):
        return np.stack((np.zeros((2, 100)), np.array([[2.] * 100, [1.] * 100])), axis=1)

    truth = np.array([[2.] * 16, [0.] * 16])
    with patch.object(inputs.controls, "_candidates", return_value=[({}, b, None), ({}, a, None)]):
        winner = _select("GP", None, None, None, None, truth, np.array([[1.], [10.]]))
    if winner is not a:
        raise AssertionError("incorrect physical-unit selection")

    for wrong in (sites[::-1], np.zeros_like(sites), sites[:14], sites + [3, 1]):
        try:
            run(x[:15], y[:15], x[15:20], y[15:20], x[20:], wrong)
        except ValueError:
            continue
        raise AssertionError("invalid or hidden layout accepted")
    print("11 controls passed synthetic center, masking, scale and selection checks")


if __name__ == "__main__":
    _synthetic()
