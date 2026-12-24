"""Decompose signed phase and disjoint-scale errors on sealed predictions only."""
from pathlib import Path
from itertools import permutations
import argparse
import json
import csv

import numpy as np


def amplitude(x):
    return np.abs(x)


def unit(x):
    # Missing phase is excluded explicitly by factors().
    return x/np.where(np.abs(x)>0, np.abs(x), 1.)


def power(x):
    return np.vdot(x.ravel(), x.ravel()).real


def factors(u, v, target_u, target_v):
    """Inputs already include square-root Parseval weights."""
    values = u, v, target_u, target_v
    if len({a.shape for a in values}) != 1 or not all(np.isfinite(a).all() for a in values):
        raise ValueError("spectra")
    ok = np.logical_and.reduce([amplitude(a)>0 for a in values])
    tot = power(target_v)
    scale = max(tot, 1.e-80)
    residual = power((v-target_v)[~ok])
    err = power(v-target_v)
    pred_power = power(v)
    u, v, target_u, target_v = (a[ok] for a in values)
    amp = (amplitude(v), amplitude(target_v))
    anchor = (unit(u), unit(target_u))
    transit = (unit(v)*anchor[0].conj(), unit(target_v)*anchor[1].conj())
    cost = []
    for mask in range(8):
        z = amp[mask & 1] * anchor[(mask >> 1) & 1] * transit[(mask >> 2) & 1]
        cost.append(power(z-target_v))
    np.testing.assert_allclose(cost[0]+residual, err, rtol=1.e-10, atol=1.e-12*(scale+pred_power))
    np.testing.assert_allclose(cost[7], 0., atol=1.e-23*scale)
    effect = np.zeros(3)
    for order in permutations(range(3)):
        mask = 0
        for k in order:
            new = mask | (1 << k)
            effect[k] += (cost[mask]-cost[new])/6.
            mask = new
    np.testing.assert_allclose(effect.sum()+residual, err, rtol=1.e-10, atol=2.e-12*(scale+pred_power))
    weight = amplitude(target_v)**2
    eligible = weight.sum()

    def alignment(x, y):
        if not eligible:
            return ""
        return float(((x*y.conj()).real*weight).sum()/eligible)

    def skill(e):
        return 100.*(1.-e/scale) if tot else ""

    report = dict(n=ok.size, nonzero=int(ok.sum()), truth=tot,
                  eligible=eligible/scale if tot else "", energy=pred_power/scale if tot else "",
                  skill=skill(err), near_cos=alignment(*anchor), relative_cos=alignment(*transit),
                  far_cos=alignment(unit(v), unit(target_v)),
                  unresolved=100.*residual/scale if tot else "")
    for i, component in enumerate(("amplitude", "anchor", "transit")):
        report[component] = 100.*effect[i]/scale if tot else ""
        report["replace_"+component] = skill(cost[1 << i]+residual)
    return report


def spectrum(x):
    if x.shape[-1] != 4:
        raise ValueError("four increments")
    # Real DFT. Count the conjugate negative frequency by weighting bin one.
    c = np.fft.rfft(x, axis=-1, norm="ortho")
    c[..., 1] *= np.sqrt(2.)
    return c


def grid(x):
    if x.ndim != 2 or x.shape[-1] != 500 or not np.isfinite(x).all():
        raise ValueError("response tensor")
    return x.astype(np.float64).reshape(-1, 5, 10, 10)[:, 1:].transpose(0, 2, 3, 1)


def rays(x):
    rays = (x[:, [3, 6], :5], x[:, [3, 6], ::-1][:, :, :5],
            x[:, :5, [4, 5]].transpose(0, 2, 1, 3),
            x[:, ::-1, [4, 5]][:, :5].transpose(0, 2, 1, 3))
    return np.concatenate(rays, axis=1)


def series(field):
    x = grid(field)
    for key, z in (("rays", x), ("texture", x-x.mean((1, 2), keepdims=True))):
        a = spectrum(rays(z))
        for i in range(1, 5):
            yield (key, 1, i+1), a[:, :, 0], a[:, :, i]
    rows, cols = np.indices((10, 10))
    distance = np.minimum.reduce([rows, cols, 9-rows, 9-cols])
    v = spectrum(x[:, distance>=3].mean(1))
    for d in range(3):
        u = spectrum(x[:, distance==d].mean(1))
        yield ("annulus", 10-2*d, 4), u, v


def diagnostic(field, target):
    for p, q in zip(series(field), series(target), strict=True):
        if p[0] != q[0]:
            raise ValueError("order")
        (kind, near, far), u, v = p
        for label, idx in (("quarter", 1), ("full", slice(None))):
            inputs = [a[..., idx] for a in (u, v, q[1], q[2])]
            yield dict(kind=kind, near=near, far=far, mode=label, **factors(*inputs))

def blocks(trial, root, work, out, pin, pack):
    import torch
    torch.set_num_threads(1)
    if trial == 23:
        from . import analysis_risk as T
        _, y, groups, choice, _ = T.read(root, pin, work/"h20", pack)
        arms = T.R.DENSE
        seeds = T.R.SEEDS
        def read(arm, seed):
            return T.reader(root, arm, seed, choice, ["fields"])["fields"]
    else:
        if trial == 21:
            from observatory.h21 import tournament as T, run as U, recover
            seeds = T.fit.SEEDS
        else:
            from observatory.h22 import tournament as T, run as U, recover
            seeds = T.B.SEEDS
            work = work/"h20"
        arms = U.FIELDS
        _, y, groups, choice, _, _ = T.evidence(root, pin, out, work)
        def read(arm, seed):
            v = recover.arrays(root, arm, seed, choice, ["fields"])
            return v["fields"][:, 0]
    for arm in arms:
        for seed in seeds:
            f = read(arm, seed)
            for panel, ids in groups.items():
                j = ids.ravel()
                yield dict(arm=arm, seed=seed, panel=panel), f[j], y[j]
        print(arm, flush=True)


def run(trial, root, work, out, pack):
    folder = Path(__file__).resolve().parent
    if trial != 23:
        folder = folder.parent/"observatory"/("h"+str(trial))
    pin, fname = (folder/"PREDICTIONS_SHA256.txt").read_text().split()
    info = json.loads((out/"design.json").read_bytes())
    if fname != "seal.json" or info["seal" if trial == 23 else "hash"] != pin:
        raise ValueError("score and publish predictions first")
    with (out/"factors.csv").open("x", encoding="utf8", newline="") as fp:
        writer = None
        count = 0
        for labels, field, target in blocks(trial, root, work, out, pin, pack):
            rows = [dict(**labels, **x) for x in diagnostic(field, target)]
            if len(rows) != 22:
                raise ValueError("incomplete diagnostics")
            if writer is None:
                writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
            for r in rows:
                if any(isinstance(x, (float, np.floating)) and not np.isfinite(x) for x in r.values()):
                    raise ValueError("invalid number")
            writer.writerows(rows)
            count += len(rows)
        print("rows", count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trial", type=int, choices=(21, 22, 23))
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pack", type=Path)
    run(**vars(p.parse_args()))
