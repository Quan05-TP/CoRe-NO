"""Two exact wave solutions with identical histories on 15 exterior sensors.

Coordinates are grid indices on the plane. For speed c=3/16 define

    u(x,y,t) = B(y-ct) + sign [F((x-9+ct)/c) - F((x-9-ct)/c)].

Each summand solves u_tt = c**2 (u_xx + u_yy). F is a C^3 step
with derivative 35/32 (1-s**2)**3 inside (-1,1) and zero outside.
The twins have the same displacement and opposite velocity perturbations
at time zero. Their difference vanishes wherever |x-9| >= c(t+1).
Every original sensor satisfies |x-9| >= 1, and c(4+1) = 15/16.
At the forecast times t=5,6 the two solutions differ on the blind square.

The ambiguity concerns these sampled sites. The initial velocity difference
is confined to a strip, not compactly supported in the blind square. Moving
one sensor to (9,4) is an exterior, equal-count positive control.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from evolve.panel import MASK


SPEED = 3 / 16


def _step(s):
    a = np.clip(s, -1., 1.)
    return .5 + a * (35 + a*a * (-35 + a*a * (21 - 5*a*a))) / 32


def _waves(sites, times):
    x, y = sites.T
    travel = SPEED * np.asarray(times)[:, None]
    common = np.cos(.63 * (y - travel)) + .2 * np.sin(1.7 * (y - travel))
    pulse = _step((x - 9 + travel) / SPEED) - _step((x - 9 - travel) / SPEED)
    return np.stack((common + pulse, common - pulse))


def generate():
    """Return observed histories and scoring targets in separate array keys."""
    sites = np.argwhere(MASK)
    control = sites.copy()
    control[np.all(sites == [4, 4], axis=1)] = [9, 4]
    control = control[np.lexsort((control[:, 1], control[:, 0]))]
    core = np.indices((10, 10)).reshape(2, -1).T + 5
    data = dict(sites=sites, revealed_sites=control,
                readings=_waves(sites, range(5)),
                revealed_readings=_waves(control, range(5)),
                y=_waves(core, [5, 6]))
    if sites.shape != (15, 2) or not np.array_equal(*data["readings"]):
        raise ValueError("The ring no longer gives identical observations")
    return data


def revealed_sign(readings, sites):
    """Decode the binary hypothesis by cancelling B at equal y at t=1."""
    i, = np.flatnonzero((sites == [9, 4]).all(1))
    j, = np.flatnonzero((sites == [7, 4]).all(1))
    return np.sign(readings[:, 1, i] - readings[:, 1, j])


def lower_bound(y):
    """Sharp two-point lower bounds for *identical* inputs and equal weights.

    For targets m+d and m-d, the pair mean MSE of any common prediction
    p is mean((p-m)**2) + mean(d**2). The triangle inequality also gives
    pair mean RMSE >= sqrt(mean(d**2)). Both minima and the corresponding
    worst-case minima are attained by m. For change, pass y[:,1]-y[:,0].
    """
    y = np.asarray(y, dtype=float)
    if y.ndim < 2 or len(y) != 2 or not y.size or not np.isfinite(y).all():
        raise ValueError("expected two finite nonempty targets")
    mse = float(np.mean(((y[0] - y[1]) / 2)**2))
    return {"mse": mse, "rmse": float(np.sqrt(mse))}


def summary():
    data = generate()
    y = data["y"]
    signs = revealed_sign(data["revealed_readings"], data["revealed_sites"])
    return dict(readings_per_example=int(data["readings"][0].size),
                identical=bool(np.array_equal(*data["readings"])),
                field=lower_bound(y), change=lower_bound(y[:, 1]-y[:, 0]),
                revealed_signs=signs.tolist())


def export(directory):
    """Write alternate public layouts and an explicitly separate target file."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    data = generate()
    for prefix, name in (("", "ring"), ("revealed_", "revealed")):
        np.savez(path / (name + ".npz"), readings=data[prefix + "readings"],
                 sites=data[prefix + "sites"])
    np.savez(path / "targets.npz", y=data["y"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export is not None:
        export(args.export)
    print(json.dumps(summary(), indent=2))
