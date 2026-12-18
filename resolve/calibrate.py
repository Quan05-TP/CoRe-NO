"""Source-only directional uncertainty. A zero update is an explicit outcome."""
from pathlib import Path
import argparse
import json
import math

import numpy as np
from evolve import panel
from .operator import predict, split, join
from .replay import PANELS, hashfile, dump, mse, assess, labels, paired


def direction(anchor, candidate, target):
    """Signed component of true residual in the proposed correction direction."""
    d = candidate-anchor
    length = np.sqrt(mse(d))
    dot = ((target-anchor)*d).mean(1)
    signed = np.divide(dot, length, out=np.zeros_like(dot), where=length>1.e-10)
    return length, signed


def threshold(scores, alpha):
    a = np.asarray(scores, float)
    n = len(a)
    k = math.floor((n+1)*alpha)
    if not 1 <= k <= n or a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("invalid one-sided quantile")
    return float(np.sort(a)[k-1])


def apply(anchor, proposal, lower):
    length = np.sqrt(mse(proposal-anchor))
    step = np.minimum(length, np.maximum(lower, 0.))
    fraction = np.divide(step, length, out=np.zeros_like(step), where=length>1.e-10)
    return anchor + fraction[:,None]*(proposal-anchor), fraction


def calibrate(public):
    lowers = {}
    for t in panel.TASKS:
        name = t+".val.npz"
        file = public/name
        if hashfile(file) != json.loads((public/"manifest.json").read_bytes())[name][1]:
            raise ValueError("validation input hash")
        with np.load(file,allow_pickle=False) as data:
            z, y = data["readings"].astype(float), data["y"].astype(float)
        if z.shape != (48,5,15) or y.shape != (48,2,100):
            raise ValueError("validation dimensions")
        mu = z[:, -1:].mean(2,keepdims=True)
        sd = np.sqrt(((z-mu)**2).mean((1,2),keepdims=True)).clip(1.e-8)
        q = np.zeros((48,5,20,20),np.float32)
        q[:,:,panel.MASK] = (z-mu)/sd
        controls, _ = predict(q)
        a, b, truth = map(split, (controls["Trace"],controls["Robust"],(y-mu)/sd))
        lowers[t] = [threshold(direction(x,p,r)[1],.1) for x,p,r in zip(a,b,truth)]
    return {t:np.min([v for family,v in lowers.items() if family!=t],0) for t in lowers}


def run(work, folder, out):
    seal = json.loads((folder/"seal.json").read_bytes())
    first = work/PANELS["H3"][0]
    for pub, _ in PANELS.values():
        for t in panel.TASKS:
            name = t+".val.npz"
            if hashfile(first/name) != hashfile(work/pub/name):
                raise ValueError("calibration source drift")
    lower = calibrate(first)
    rows = []
    for h, (pub,raw) in PANELS.items():
        for t in panel.TASKS:
            f = t+".test.npz"
            path = work/raw/f
            if hashfile(path) != json.loads((Path("latent/results")/h/"seal.json").read_bytes())["sources"][f]:
                raise ValueError("target changed")
            target, ids, arms, _, sd = assess(folder/(h+"_"+t+".npz"),path,work/pub/f,seal)
            a, b, y = map(split, (arms["Trace"],arms["Robust"],target))
            pieces, log = [], {}
            for j, key in enumerate(("mid","delta")):
                value, frac = apply(a[j],b[j],lower[t][j]*sd)
                pieces.append(value)
                length, s = direction(a[j],b[j],y[j])
                log[key+"_lower"] = lower[t][j]
                log[key+"_active"] = float((frac>0).mean())
                log[key+"_covered"] = float((s>=lower[t][j]*sd).mean())
            adjusted = join(*pieces)
            for k, proj in (("field", lambda z:z),("change", lambda z:split(z)[1])):
                errors = {arm: np.sqrt(mse(proj(v)-proj(target))) for arm,v in
                          dict(arms,Adjusted=adjusted).items()}
                res = paired(errors, labels(t,ids), "Adjusted",
                             ["Trace", "TraceOff","DriftOff","Unshrunk","Spectrum","Transport","NoChange"])
                rows.append(dict(panel=h,task=t,metric=k,**log,**res))
    dump(out/"calibration.csv",rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("work", "folder", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
