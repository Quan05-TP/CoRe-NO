"""Post-selection AR sensitivity check, exclusively on train data.

Usage: python -m fieldcv.airfoil_audit --root DATA --pairs PAIR_DIRECTORY

The original strict pair IDs and external scores are frozen. Tightening
the field radius only discards points from each side's mutual-nearest
matches. A small normalized radius does not imply exact coincidence, so
also report actual Euclidean distances in chord units and radius zero.

RMSE uses equal point and channel weights and the original full-train
channel SDs. 'direction', 'speed' and 'both' map each member's field to
the pair's common mean inflow angle and/or geometric mean speed using
the same SDs. Velocity rotates, pressure scales quadratically with speed
and turbulent kinematic viscosity scales linearly at fixed unit chord.
This is a diagnostic change of units and basis, not a new CFD solution.
'dimensionless' additionally reports flow-frame u/U, v/U, (p/rho)/U^2,
nu_t/(U*c), c=1 with their own train SDs, a DIFFERENT scoring scale.
No coordinates are rotated or interpolated. Results after filtering
are conditional on the original selection, not fresh statistical tests.
"""
import os

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from .data import _split
from .physical_pairs import identity, register

CHANNELS = ("u", "v", "p_over_rho", "nut")
RADII = (.025, .01, .005, .001, 0.)


def transform(y, radians, ratio):
    """Rotate the velocity only and apply dimensional speed factors."""
    c, s = np.cos(radians), np.sin(radians)
    u, v, p, nut = np.moveaxis(y, -1, 0)
    return np.stack((ratio*(u*c-v*s), ratio*(u*s+v*c),
                     ratio**2*p, ratio*nut), axis=-1)


def selected(folder, sites):
    path = folder / f"AR_{sites}_strict.csv.gz"
    with gzip.open(path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["close"] == "True" and float(r["hidden_rmse"]) >= 1.:
                if r["registered"] != "True":
                    raise ValueError("unregistered close pair")
                yield r


def errors(delta, scale, label):
    if not len(delta):
        return {}
    squared = (delta/scale)**2
    mse = squared.mean(0)
    metrics = {"rmse": np.sqrt(mse.mean()), "no_nut_rmse": np.sqrt(mse[:3].mean())}
    for k, channel in enumerate(CHANNELS):
        metrics[channel+"_rmse"] = np.sqrt(mse[k])
        metrics[channel+"_mse_fraction"] = mse[k]/mse.sum() if mse.sum() else 0.
    if label == "raw":
        metrics["largest_point_mse_fraction"] = (
            squared.sum(1).max()/squared.sum() if squared.sum() else 0.)
        for name, value in zip(CHANNELS, np.sqrt(np.mean(delta**2, 0))):
            metrics[name+"_physical_rmse"] = value
    return {label+"_"+k: v for k, v in metrics.items()}


def rematch(q, y, velocity, scale, nondim_scale, side):
    """Yield field sensitivity on one side with unchanged object ordering."""
    a, b, d = register(*q)
    physical = np.linalg.norm((q[0][a]-q[1][b])*[8., 4.], axis=1)
    targets = np.stack((y[0][a], y[1][b]))
    speed = np.linalg.norm(velocity, axis=1)[:, None]
    angle = np.arctan2(velocity[:, 1], velocity[:, 0])[:, None]
    mean_angle = np.angle(np.exp(1j*angle).mean())
    ratio = np.sqrt(speed.prod())/speed
    fields = dict(raw=targets, direction=transform(targets, mean_angle-angle, 1.),
                  speed=transform(targets, 0., ratio),
                  both=transform(targets, mean_angle-angle, ratio),
                  dimensionless=transform(targets, -angle, 1./speed))
    for radius in RADII:
        use = d <= radius
        n = int(use.sum())
        coverage = n/max(map(len, q))
        row = dict(side=side, radius=radius, left=len(q[0]), right=len(q[1]), common=n,
                   coverage=coverage, sufficient=n >= 2 and coverage >= .5,
                   mean_distance=d[use].mean() if n else None,
                   max_distance=d[use].max() if n else None,
                   mean_chord_distance=physical[use].mean() if n else None,
                   max_chord_distance=physical[use].max() if n else None)
        for name, field in fields.items():
            sd = nondim_scale if name == "dimensionless" else scale
            row.update(errors(field[0, use]-field[1, use], sd, name))
        yield row


def check(data, groups, folder):
    y, q = data["y"].astype(float), data["q"].astype(float)
    x = data["x"]
    if (not data["xm"].all() or not (data["w"] > 0).all() or y.shape[1:] != (256, 4)
            or not np.all(x[:, :, 3:5] == x[:, :1, 3:5])):
        raise ValueError("expected complete AR training view and constant case inflow")
    inflow = x[:, 0, 3:5].astype(float)
    speed = np.linalg.norm(inflow, axis=1)
    if speed.min() <= 0:
        raise ValueError("positive speed expected")
    angle = np.arctan2(inflow[:, 1], inflow[:, 0])
    nondim_scale = transform(y, -angle[:, None], 1./speed[:, None]).std((0, 1))
    scale = y.std((0, 1))
    if min(scale.min(), nondim_scale.min()) <= 0.:
        raise ValueError("degenerate metric")
    index = {identity("AR", i): i for i in range(len(groups))}
    for sites in (0, 16):
        for r in selected(folder, sites):
            i, j = index[r["a"]], index[r["b"]]
            if groups[i] == groups[j]:
                raise ValueError("within group pair")
            pair = dict(sites=sites, a=r["a"], b=r["b"], driver=float(r["driver"]),
                        sensor_rmse=float(r["sensors"]), external_max_distance=float(r["x_max"]),
                        sensor_max_distance=float(r["sx_max"]), speed_a=speed[i], speed_b=speed[j],
                        angle_a_deg=np.degrees(angle[i]), angle_b_deg=np.degrees(angle[j]))
            sides = []
            for side in ("visible", "hidden"):
                masks = [(q[k, :, 1] < .5) == (side == "visible") for k in (i, j)]
                xy = [q[k, m] for k, m in zip((i, j), masks)]
                val = [y[k, m] for k, m in zip((i, j), masks)]
                rows = list(rematch(xy, val, inflow[[i, j]], scale, nondim_scale, side))
                original = rows[0]
                if (original["common"] != int(r[side+"_common"]) or
                        not np.isclose(original["raw_rmse"], float(r[side+"_rmse"]), atol=1.e-7)):
                    raise ValueError("failed to reproduce original pair")
                sides.append(rows)
            for v, h in zip(*sides):
                valid = v["sufficient"] and h["sufficient"]
                ext = max(pair["external_max_distance"], pair["sensor_max_distance"])
                for row in (v, h):
                    yield dict(**pair, **row, both_sides_sufficient=valid,
                               external_within_radius=ext <= row["radius"],
                               selected_at_radius=valid and v["raw_rmse"] <= .25 and h["raw_rmse"] >= 1.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    args = parser.parse_args()
    data, groups, _ = _split(args.root / "AR", "train")
    rows = list(check(data, groups, args.pairs))
    if not rows:
        raise ValueError("no qualifying pairs to verify")
    path = args.pairs / "airfoil_check.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path, len(rows), "rows")


if __name__ == "__main__":
    main()
