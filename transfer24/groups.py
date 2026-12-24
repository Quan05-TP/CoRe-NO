"""Raw, unscaled development metadata. Only historical and simulated cases."""
from pathlib import Path
import numpy as np
from observatory.h22 import bank as B

EXTRA = ("strata", "bumps", "bumpforce", "slab")
NAMES = (*B.SOURCE[:6], *("cross."+k for k in EXTRA), *B.SOURCE[6:])
METHODS = ("Twelve", "Thermal1Now")


def distributions(sim, pack, key="fit", cap=6144):
    data = B.rows(sim, key)
    old = [x[:cap] for x in data]
    extra = [np.load(pack/(key+"."+k+".npy"), mmap_mode="r", allow_pickle=False)[:cap, :140]
             for k in EXTRA]
    return dict(zip(NAMES, old[:6]+extra+old[6:], strict=True))


def arrays(sim, pack, mode, key="fit", cap=6144):
    if key not in B.FOLDS or mode not in METHODS:
        raise ValueError("bank")
    return {k:B.select(x,mode) for k,x in distributions(sim,pack,key,cap).items()}


def history(sim, mode):
    return {k:B.select(x,mode) for k,x in B.dev(sim).items()}


def describe(x):
    z,y,s = B.split(x)
    size = B.rms(y)
    speed = B.rms(z[:, :8]-z[:, 8:16])
    t = np.maximum(s, 1.e-8)
    c = B.rms(y-y.mean(1, keepdims=True))
    return np.median(np.stack([s,speed,size/t,c/t,np.abs(y.mean(1))/t,
                               np.max(np.abs(z),axis=1)]),axis=1)


if __name__ == "__main__":
    import sys
    sim,pack = map(Path, sys.argv[1:3])
    for mode in sys.argv[3:]:
        d = arrays(sim, pack, mode)
        d.update({"history."+k:v for k,v in history(sim,mode).items()})
        for k,x in d.items():
            print(mode, k, len(x), *np.round(describe(x),4))
