"""Training tables for inverse design. Read only simulated states."""
from pathlib import Path
import json
import numpy as np
from . import groups as G
from .varying import extraction

B = G.B
KEYS = ("stripes","lens","plate","radiant")
NAMES = [*KEYS,"strata","bumps","slab","bumpforce"]
SLICES = {"fit":slice(0,112),"cal":slice(112,118),"dev":slice(118,124),"check":slice(124,128)}
TIMES = np.array([14,17,23,30,36,42,48,54,61,67,73,79,86,92,97])


def index(fold,key):
    x = np.arange(128)[SLICES[fold]]
    if key=="plate":
        # At both resolutions keep whole simulations on the same fold.
        x = (2*x[:,None]+[0,1]).reshape(-1)
        return np.column_stack([x,x+256]).reshape(-1)
    if key in ("stripes","lens","radiant"):
        return x
    raise ValueError(key)


def load(path,idx,transpose=False):
    key = path.name
    if key not in KEYS:
        raise ValueError("source")
    target = np.asarray(idx,dtype=int)
    if len(target)!=len(np.unique(target)) or not len(target):
        raise ValueError("empty or duplicated")
    pieces = []
    for i in target:
        with np.load(path/f"draw{i:05d}.npz",allow_pickle=False) as z:
            if key=="plate":
                u = z["trajectory"]
                if u.shape!=(4,100,20,20) or int(z["seed"])!=87536489+1367*i or transpose:
                    raise ValueError("physical chronology")
                # Group by initial state, then cutoff time.
                v = u[:,TIMES[:,None]+np.arange(-12,3)]
                x = extraction(v.reshape(-1,15,20,20))
            else:
                name = "transpose" if transpose else "x"
                if int(z["index"])!=i:
                    raise ValueError("cohort")
                x = z[name]
                if x.shape!=(128,640):
                    raise ValueError("wave records")
            if (x.shape[1]!=640 or not np.isfinite(x).all()
                    or not np.array_equal(x[:,124:140],x[:,140+B.CENTER])):
                raise ValueError("geometry")
            pieces.append(x)
    return np.concatenate(pieces)


def new(path,key,fold="fit",transpose=False):
    return load(path/key,index(fold,key),transpose)


def study(root,mode,fold,sim=None,pack=None):
    z = {}
    for key in KEYS:
        z[key] = B.select(new(root/"training",key,fold),mode)
    if sim is not None:
        if fold=="check":
            raise ValueError("no extra check")
        extra = G.distributions(sim,pack,key=fold,cap=16384)
        for key in NAMES[len(KEYS):]:
            z[key] = B.select(extra["cross."+key],mode)
    return z


def units(d,mode):
    y = B.select(d,mode)
    x,v,s = B.split(y)
    return np.column_stack([x,v/s[:,None]]),s
