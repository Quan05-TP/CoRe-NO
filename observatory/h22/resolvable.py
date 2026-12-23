"""Deterministic resolution check using only the 16 pilot entries.

Reject a whole slab archive when its pilot is duplicated, within the file
or anywhere in the original slab cohort. Keep identical laws, initial
conditions, numerical grids, horizontal views, cadence and partition.
Retain the latest resolvable window that avoids all old pilot rows.
"""
import json,sys,time
from pathlib import Path
import numpy as np
from hashlib import sha256

from . import blocks

COUNT=416
NAMES=("strata","bumps","bumpforce","slab")
CENSUS=(3,22,25,31,47,52,75,101,109,117,126,128,147,150,166,173,176,
        184,190,196,222,236,238,244,257,260,301,311,362,371,385,395,403,408)

def pilots(a):
    x=np.ascontiguousarray(a[:,:16],dtype="<f4")
    if x.shape!=(32,16) or not np.isfinite(x).all():raise ValueError("pilot")
    return [v.tobytes() for v in x]

def conflicts(tables):
    owner={}
    bad=set()
    for i,rows in enumerate(tables):
        for v in rows:
            if v in owner:bad.update([i,owner[v]])
            else:owner[v]=i
    return tuple(sorted(bad)),set(owner)

def scan(folder):
    def read(i):
        with np.load(folder/"slab"/f"{i:04d}.npz",allow_pickle=False)as v:
            return pilots(v["x"])
    return conflicts(read(i)for i in range(COUNT))

def candidates(steps,stride):
    for multiple in range(1,steps//stride+1):
        yield steps-stride*multiple

def save(path,**kwargs):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():raise FileExistsError(path)
    with path.with_suffix(".part").open("wb")as f:np.savez(f,**kwargs)
    path.with_suffix(".part").replace(path)

def rerun(i,forbidden,output):
    import torch
    from . import crossslab as S,crosswave as W
    seed=35463202+i
    n,dt,burn,gap=S.config(i)
    steps,stride=round(burn/dt),round(gap/dt)
    box,flag=S.start(seed,n,dt)
    # Cache only observations on a common cadence, with an unchanged
    # sub-step alignment. This needs only one integration.
    possible=list(candidates(steps,stride))
    frames={}
    safety={}
    for k in range(steps+13*stride+1):
        if k and not (steps-k)%stride:
            frames[k]=box.view().reshape(4,8,20,20).transpose(0,1).clone()
            if k>=14*stride:safety[k]=box.residuals()
        elif k==0 and steps%stride==0:
            frames[k]=box.view().reshape(4,8,20,20).transpose(0,1).clone()
        if k<steps+13*stride:box.step()
    grid=json.loads(Path(__file__).with_name("geometry.json").read_bytes())
    ix,iy,t=np.asarray(grid["grid"][:16]).T
    for cut in possible:
        last=cut+14*stride
        u=torch.stack([frames[cut+j*stride]for j in range(15)],2).flatten(0,1).numpy()
        selected=pilots(u[:,12+t,ix,iy])
        if len(set(selected))<32 or not forbidden.isdisjoint(selected):continue
        # The replay time is now final. Do not rank candidate outputs.
        r=safety[last]
        if r["wall"]>.00005 or r["div"]>.0001 or r["peak"]>2.5 or r["count"]:
            raise ValueError(("solver",i))
        x,d=W.project(u)
        if pilots(x)!=selected:raise ArithmeticError("projection")
        save(output,x=x,d=d,seed=8*seed+np.arange(8),flag=np.full(8,flag),
            unit=seed,cfg=(n,dt,cut*dt,gap),original=(n,dt,burn,gap),steps=cut,
            shift=(steps-cut)//stride,**r)
        return
    raise ValueError(("no admissible earlier window",i))

def digest(f):return sha256(f.read_bytes()).hexdigest()

def run(old,new):
    import torch
    torch.set_num_threads(1)
    started=time.monotonic()
    bad,forbidden=scan(old)
    if bad!=CENSUS:raise ValueError(("pilot mismatch",bad))
    if new.resolve()==old.resolve():raise ValueError("separate archives required")
    records=[]
    for i in range(COUNT):
        name=f"slab/{i:04d}.npz"
        src=old/name
        f=new/name
        if i in bad:
            if not f.exists():rerun(i,forbidden,f)
            with np.load(f,allow_pickle=False)as data:
                signed=pilots(data["x"])
                if int(data["unit"])!=35463202+i or len(set(signed))!=32 or not forbidden.isdisjoint(signed):
                    raise ValueError(("pilot",i))
                forbidden.update(signed)
                records.append(dict(index=i,fold=blocks.fold(i,"slab"),shift=int(data["shift"]),
                    original=data["original"].tolist(),cfg=data["cfg"].tolist(),
                    source=digest(src),sha=digest(f)))
                print(len(records),i,int(data["shift"]),round(time.monotonic()-started,1),flush=True)
        else:copy(src,f)
    found,keys=scan(new)
    if found or len(keys)!=32*COUNT:raise ValueError("residual overlap")
    meta=dict(order=list(bad),records=records,unique=len(keys))
    f=new/"changes.json"
    if not f.exists():
        with f.open("xb")as w:w.write((json.dumps(meta,allow_nan=False,indent=1)+"\n").encode())
    elif json.loads(f.read_bytes())!=meta:raise ValueError("different record")
    print("done",len(records),len(keys),digest(f),flush=True)

def copy(src,dest):
    dest.parent.mkdir(exist_ok=True,parents=True)
    if not dest.exists():
        with dest.with_suffix(".part").open("wb")as w:w.write(src.read_bytes())
        dest.with_suffix(".part").replace(dest)
    if digest(src)!=digest(dest):raise ValueError(dest)

def rest(old,new):
    for name,n in zip(NAMES[:3],(68,68,1056)):
        for i in range(n):
            f=Path(name)/f"{i:04d}.npz"
            copy(old/f,new/f)
        print("copied",name,n,flush=True)

def verify(root):
    """Verify replacement witnesses and time grid without seeing a forecast."""
    from . import crossslab as S
    f=root/"changes.json"
    doc=json.loads(f.read_bytes())
    records=doc["records"]
    if doc["order"]!=list(CENSUS)or [v["index"]for v in records]!=list(CENSUS):
        raise ValueError("repair census")
    for r in records:
        i=r["index"]
        p=root/"slab"/f"{i:04d}.npz"
        if r["sha"]!=digest(p) or r["fold"]!=blocks.fold(i,"slab"):
            raise ValueError("repair record")
        n,dt,burn,gap=S.config(i)
        cfg=r["cfg"]
        steps,g=round(burn/dt),round(gap/dt)
        shift=r["shift"]
        start=steps-shift*g
        if start<0 or shift<1 or cfg!=[n,dt,start*dt,gap] or r["original"]!=[n,dt,burn,gap]:
            raise ValueError("shift grid")
        with np.load(p,allow_pickle=False)as v:
            if v["unit"]!=35463202+i or int(v["steps"])!=start or v["cfg"].tolist()!=cfg:
                raise ValueError("changed simulation")
            if v["original"].tolist()!=r["original"] or int(v["shift"])!=shift:
                raise ValueError("changed times")
    bad,pil=scan(root)
    if bad or len(pil)!=COUNT*32 or doc["unique"]!=len(pil):raise ValueError("resolution")
    return digest(f)

if __name__=="__main__":
    {"slab":run,"others":rest}[sys.argv[1]](*map(Path,sys.argv[2:]))
