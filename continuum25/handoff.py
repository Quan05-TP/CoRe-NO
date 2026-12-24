"""A single input boundary for every official and historical reader."""
from pathlib import Path
import json,sys
import numpy as np
from . import blind as B,intake as I
PIN="b9c9462c60c33b0b4b20cc99949858b449f9e96f070d532a4fb42b412aeef364"
MAIN=1657
OTHER=200
FULL=MAIN+OTHER
TRAIN="df5cbc4f50cb2955694d23729b47727b6d45de2f254e2017514894355be9e00a"
MODES=I.MODES[:2]
BUS="Response.Inward"


def choice(pilot):
    if pilot.ndim!=2 or pilot.shape[1]!=16:
        raise ValueError("pilot only")
    return pilot.mean(1,dtype=np.float64)>.244


def checksum(path):
    return B.digest(path)


def read(root,mode,extra=False,pin=None):
    if not extra:
        return B.load(root/"anonymous",mode,PIN)
    if not pin or len(pin)!=64:
        raise ValueError("second panel digest")
    p=root/"scatter"
    v=p/"scatter.json"
    if checksum(v)!=pin:
        raise ValueError("auxiliary manifest")
    a=json.loads(v.read_bytes())
    f=p/(mode+".npy")
    x=np.load(f,allow_pickle=False)
    r=a["arrays"][mode]
    if (a["count"]!=OTHER or x.shape!=(OTHER,75)or x.dtype!=np.float32 or
        r!=dict(array=I.tag(x),file=checksum(f),positions=I.tag(I.arrays()[mode]))
        or not np.isfinite(x).all()):
        raise ValueError("auxiliary input")
    return x


def join(root,mode,pin):
    # Stack for efficient inference. No test-set normalization.
    return np.ascontiguousarray(np.concatenate([read(root,mode),read(root,mode,True,pin)]))


def dump(path,**items):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        raise FileExistsError(str(path))
    tmp=path.with_suffix(".part.npz")
    np.savez(tmp,**items)
    tmp.replace(path)


def receipt(path,record):
    b=(json.dumps(record,sort_keys=True,allow_nan=False,indent=1)+"\n").encode()
    if path.is_file():
        if path.read_bytes()!=b:
            raise ValueError("already published")
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("xb")as h:
            h.write(b)
    return checksum(path)
