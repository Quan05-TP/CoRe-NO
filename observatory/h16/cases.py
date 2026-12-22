"""Independent cohorts and controls for the transfer mechanism study."""
from pathlib import Path
import json,sys
import numpy as np
from observatory.h15 import pack,protocol,holdout
from observatory.h15.ranges import read,write,sha,npfile

PLANS=("FourHybrid","Thermal1Now")
HOLDOUTS=("Inclusions","Discontinuous","Thermal")
SIZES=(400,400,200)
PERMUTE=48621
def columns(cache,lag):
    x=cache["x"]
    if x.ndim==3:x=x[None]
    if x.shape[1:]!=(len(lag),20,20) or x[:,:,5:15,5:15].any() or not np.isfinite(x).all():
        raise ValueError("mask")
    out={}
    for name in PLANS:
        u,v,t,h=pack.layout(name).T
        ix=np.array([lag.index(int(-l))for l in t])
        if h.any() or len(set(zip(u,v,t)))!=75 or np.any(((5<=u)&(u<15))&((5<=v)&(v<15))):
            raise ValueError("invalid plan")
        out[name]=x[:,ix,u,v]
    if not np.array_equal(out[PLANS[0]][:,:16],out[PLANS[1]][:,:16]):raise ValueError("pilot")
    return out

def previous(h14,h15):
    history=json.loads((h14/"acoustic"/"initial.json").read_bytes())["records"]
    prior={r["sha256"]for r in history}
    for k in ("Acoustic","MoreWave","Maze"):
        prior.update(json.loads((h15/"audit"/(k+".json")).read_bytes())["initial"])
    return prior

def thermal_cases(root,split):
    n=40 if split=="test"else 8
    for i in range(n):
        key=f"{split}/therm{i:02d}"
        proof=json.loads((root/"proof"/(key+".json")).read_bytes())
        f=root/"cache"/(key+".npz")
        if proof["input"]!=sha(f.read_bytes()):raise ValueError(key)
        q=read(f)
        if set(q)!={"x","t"}or q["x"].shape!=(5,25,20,20):raise ValueError("scalar")
        yield key,proof,columns(q,tuple(range(24,-1,-1)))

def acoustic_cases(root):
    from . import sound
    for r in sound.selection():
        key="sound/"+r["group"]
        proof=json.loads((root/"proof"/(key+".json")).read_bytes())
        f=root/"cache"/(key+".npz")
        if proof["input"]!=sha(f.read_bytes())or any(proof[k]!=r[k]for k in r):raise ValueError(key)
        q=read(f)
        if set(q)!={"x","lags"}or tuple(q["lags"])!=sound.LAGS:raise ValueError(key)
        yield key,proof,columns(q,sound.LAGS)

def store(root,h14,h15):
    prior=previous(h14,h15)
    used=set()
    drivers=set()
    temp_seeds=set()
    archive={}
    z=[]
    for key,proof,p in acoustic_cases(root):
        if proof["initial"]in prior|used:raise ValueError("repeated pressure "+key)
        used.add(proof["initial"])
        archive[key]=proof
        z.append(p)
    dev={i for k,q,_ in thermal_cases(root,"train")for i in q["drivers"]}
    for key,proof,p in thermal_cases(root,"test"):
        temp_seeds.update(proof["initial"])
        for t in proof["drivers"]:
            if t in dev|drivers:raise ValueError("repeated forcing")
            drivers.add(t)
        archive[key]=proof
        z.append(p)
    if (len(drivers),len(used),len(temp_seeds))!=(200,800,1):raise ValueError("inventory")
    order=np.random.default_rng(PERMUTE).permutation(sum(SIZES))
    index=root/"index"/"manifest.json"
    write(index,dict(entries=archive,pressure=len(used),heating=len(drivers),
              temp_starts=len(temp_seeds),prior=len(prior),sizes=SIZES))
    raw={}
    for name in PLANS:
        matrix=np.vstack([p[name]for p in z])[order]
        if matrix.shape!=(1000,75)or matrix.dtype!=np.float32:raise ValueError("shape")
        for a,b in ((name,matrix),("pilot",matrix[:,:16])):
            f=root/"blind"/(a+".npz")
            npfile(f,x=b)
            raw[a]=sha(f.read_bytes())
    write(root/"blind"/"manifest.json",dict(queries=raw,identity=sha(index.read_bytes())))
    print(sha((root/"blind"/"manifest.json").read_bytes()))

def training_checks(root):
    # 40 development examples, never used to fit weights or select training checkpoints.
    groups=list(thermal_cases(root,"train"))
    y=np.vstack([read(root/"reference"/(k+".npz"))["y"]for k,q,p in groups])
    for n in PLANS:
        x=np.vstack([p[n]for k,q,p in groups])
        npfile(root/"development"/("thermal_"+n+".npz"),x=x,y=y)

if __name__=="__main__":
    if len(sys.argv)==2:training_checks(Path(sys.argv[1]))
    else:store(*map(Path,sys.argv[1:4]))
