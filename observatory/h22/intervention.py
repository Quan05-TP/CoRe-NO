"""Reserved factorial probes. Never expose a confirmation response to a fit.

Adjacent quartets are excitation (outer) by medium (inner).
Slab views share a start. Heating starts in one file share a clock.
"""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import blocks
from ..h21 import exterior as E

NAMES=("strata","bumps","bumpforce","slab")
ROWS=(1024,1024,128,256)
COUNTS=(4,4,32,32)
CLUSTERS=(256,256,8,8)
TOTAL=sum(ROWS)
ACOUSTIC=sum(ROWS[:2])
LENGTH=TOTAL+ACOUSTIC
FILE="intervention.npy"
SHAPE=(LENGTH,16)
PREFIX="counter_"

def files(cross,name):
    bound=COUNTS[NAMES.index(name)]
    return [Path(cross)/name/f"{i:04d}.npz"for i in range(bound)
            if blocks.fold(i,name)=="confirm"]

def raw(cross):
    dig={}
    arrays=[]
    for name,n in zip(NAMES,ROWS):
        vs=[]
        for f in files(cross,name):
            dig[name+"/"+f.name]=E.digest(f)
            with np.load(f,allow_pickle=False)as v:
                x=v["x"][:,:124].astype("<f4")
            if not np.isfinite(x).all() or x.shape[1]!=124 or len(x)%4:
                raise ValueError(f)
            vs.append(x)
        if sum(map(len,vs))!=n:raise ValueError(name)
        arrays.extend(vs)
    return np.ascontiguousarray(np.vstack(arrays)),dig

def checked(x):
    if x.shape!=(TOTAL,124)or x.dtype!=np.dtype("<f4")or not np.isfinite(x).all():
        raise ValueError("confirmation shape/precision")
    return x

def prepare(cross,pack):
    a,dig=raw(cross)
    checked(a)
    f=pack/FILE
    if not f.exists():
        with f.open("xb")as w:np.save(w,a,allow_pickle=False)
    if not np.array_equal(a,checked(np.load(f,allow_pickle=False))):
        raise ValueError("confirmation changed")
    return a,dict(rows=ROWS,inputs=E.digest(f),archives=dig,
                  order=sha256(a.tobytes()).hexdigest())

def read(pack,doc=None):
    meta=(doc or json.loads((pack/"data.json").read_bytes()))["intervention"]
    f=pack/FILE
    if E.digest(f)!=meta["inputs"]:raise ValueError("probe digest")
    x=checked(np.load(f,allow_pickle=False))
    if sha256(x.tobytes()).hexdigest()!=meta["order"]:raise ValueError("probe order")
    # Reflect the acoustic driver here. No sign intervention for convection.
    return np.concatenate([x,-x[:ACOUSTIC]])

def inputs(pack,mode,device="cuda"):
    from ..h21.matches import inputs
    return inputs(read(pack),mode,device=device)
