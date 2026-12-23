"""Curator side only. The training programs do not import this module."""
from pathlib import Path
import json
import numpy as np
from . import reserve,outgroup,panel,bank,turbulent
from ..h21.panels import aligned
from ..h20 import stream

MAIN=("Wave-Layer","Wave-Gauss","Forced","Volume","Elastic","Turbulent")
ALL=MAIN+("Convection",)
SHAPE=((240,1),(240,1),(48,5),(26,8),(20,8),(10,13),(1,13))
MASS=np.array([1/6.]*6)
CENTER=bank.CENTER

def rosters():
    return [list(reserve.roster()),[("Elastic",i,len(outgroup.CUTS))for i in outgroup.SAMPLE]+[
           ("Convection",0,len(outgroup.CUTOFF))],
            [("Turbulent",i,len(turbulent.CUTS))for i in range(turbulent.COUNT)]]

def indices():
    first,extra=reserve.perm(),outgroup.perm()
    idx=np.r_[first,len(first)+extra,len(first)+len(extra)+turbulent.perm()][panel.permutation()]
    # idx maps row in public observation table to row in full roster.
    if not np.array_equal(np.sort(idx),np.arange(panel.COUNT)):raise ValueError("permutation")
    return idx

def groups():
    index=np.argsort(indices())
    lut={k:[]for k in ALL}
    n=0
    for part in rosters():
        for key,i,c in part:
            lut[key].append(index[n:n+c])
            n+=c
    if n!=len(index):raise ValueError("count")
    result={k:np.stack(lut[k])for k in ALL}
    if [z.shape for z in result.values()]!=list(SHAPE):raise ValueError("shape")
    return result

def load(root,pin,labels,blind):
    from . import lock
    receipt=lock.verify(root,pin)
    if receipt["panel"]!=panel.PANEL:raise ValueError("unbound")
    observed=panel.release(blind)
    inputs=[]
    targets=[]
    a,b,t=np.transpose(stream.GRID)
    for name,expected,(key,*_)in zip(("cohort","outgroup","turbulent"),rosters(),panel.MANIFESTS):
        f=labels/(name+".json")
        if panel.digest(f)!=json.loads((blind/key).read_bytes())["cohort"]:raise ValueError("hash")
        source=json.loads(f.read_bytes())["entries"]
        if [(q["key"],q["index"],q["n"])for q in source]!=expected:raise ValueError("roster")
        for e in source:
            k,i,n=e["key"],e["index"],e["n"]
            cx=labels/k/"cache"/(str(i)+".npz")
            cy=labels/k/"reference"/(str(i)+".npz")
            proof=labels/k/"proof"/(str(i)+".json")
            if json.loads(proof.read_bytes())!=e["meta"]:raise ValueError("metadata")
            if panel.digest(cx)!=e["meta"]["input"]or panel.digest(cy)!=e["meta"]["response"]:
                raise ValueError("digest")
            with np.load(cx,allow_pickle=False)as z:
                x=z["x"].reshape(n,13,20,20)
            if x[:,:,5:15,5:15].any():raise ValueError("visible interior")
            inputs.append(x[:,12+t,a,b])
            with np.load(cy,allow_pickle=False)as z:
                y=aligned(z["delta"])
            if y.shape!=(n,500):raise ValueError((k,i))
            targets.append(y)
    np.testing.assert_array_equal(observed,np.vstack(inputs)[indices()].astype("<f4"))
    return observed,np.vstack(targets)[indices()].astype("f8"),groups()
