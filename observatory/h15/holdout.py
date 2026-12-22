"""Offline curator. Pin an anonymous input permutation, never open responses.
One isolated counterfactual query per fixed layout. The only common
pre-action feature passed to the policy is the 16-value raw pilot.
"""
import json,hashlib,sys
import numpy as np
from pathlib import Path
from . import pack,screen,multi
from .ranges import write,sha,npfile,read
SIZES=dict(Acoustic=128,MoreWave=272,RB=140,FreshRB=70,MoreRB=63)
def digest(f):return sha(f.read_bytes())
def manifest(root):
    ids=set()
    initial=set()
    inventory={}
    raw=[]
    for key,n in SIZES.items():
        j=json.loads((root/"audit"/(key+".json")).read_bytes())
        if digest(root/"answers"/(key+".npz"))!=j["response"]:raise ValueError("response checksum")
        base=root/"wide"/(key+".npz")
        data=read(base)
        vfile=root/"velocity"/(key+".npz")
        vec=read(vfile)
        if set(data)!={"group","x","block"}or set(vec)!={"velocity","group"}:raise ValueError("schema")
        if not np.array_equal(vec["group"],data["group"])or not np.array_equal(data["group"],j["group"]):raise ValueError("order")
        group=set(j["group"])
        ic=set(j["initial"])
        if len(group)!=n or len(ic)!=(n if key in ("Acoustic","MoreWave")else n//7):
            raise ValueError("independent units")
        if group&ids or ic&initial:raise ValueError("overlap")
        ids.update(group)
        initial.update(ic)
        inventory[key]=dict(x=digest(base),v=digest(vfile),response=j["response"],
           audit=digest(root/"audit"/(key+".json")),n=n,starts=len(ic))
        z=np.column_stack([data["x"].reshape(n,-1),vec["velocity"].reshape(n,-1)])
        if not np.isfinite(z).all():raise ValueError("input")
        raw.append(z)
    assert len(ids)==673 and len(initial)==439
    return np.vstack(raw),inventory

def export(root,plans=screen.NAMES):
    x,inventory=manifest(root)
    path=root/"blind"
    order=np.random.default_rng(1500320).permutation(len(x))
    npfile(root/"curator"/"permutation.npz",order=order)
    files={}
    pilot=None
    for name in plans:
        plan=pack.layout(name)
        idx=multi.index(plan)
        if (len(set(idx))!=75 or (plan[:,2]>0).any()or
            ((plan[:,:2]>=5)&(plan[:,:2]<15)).all(1).any()):raise ValueError("unavailable reading")
        z=x[order[:,None],idx[None,:]]
        if pilot is None:pilot=z[:,:16].copy()
        if not np.array_equal(pilot,z[:,:16]):raise ValueError("different pilot")
        f=path/(name+".npz")
        npfile(f,x=z)
        files[name]=dict(sha=digest(f),layout=sha(plan.astype("<i8").tobytes()))
    npfile(path/"pilot.npz",x=pilot)
    write(root/"curator"/"holdout.json",dict(inventory=inventory,queries=files,pilot=digest(path/"pilot.npz")))
    print("held inputs",len(x),len(plans),digest(root/"curator"/"holdout.json"))
if __name__=="__main__":export(Path(sys.argv[1]))

def stress(root,plans):
    d=read(root/"wide"/"Maze.npz")
    j=json.loads((root/"audit"/"Maze.json").read_bytes())
    if digest(root/"answers"/"Maze.npz")!=j["response"]:raise ValueError("label integrity")
    if set(d)!={"x","group","block"}or len(d["group"])!=96 or list(d["group"])!=j["group"]:
        raise ValueError("order")
    x=d["x"].reshape(96,-1)
    out=root/"stress"
    order=np.random.default_rng(7150023).permutation(len(x))
    npfile(root/"curator"/"maze_order.npz",order=order)
    files={}
    pilot=None
    for name in plans:
        plan=pack.layout(name)
        idx=multi.index(plan)
        if np.any(plan[:,3]!=0)or len(set(idx))!=75 or np.any(plan[:,2]>0):
            raise ValueError("invalid maze layout")
        y=x[order[:,None],idx[None,:]]
        if pilot is None:pilot=y[:,:16].copy()
        if not np.array_equal(y[:,:16],pilot):raise ValueError("pilot mismatch")
        file=out/(name+".npz")
        npfile(file,x=y)
        files[name]=dict(sha=digest(file),layout=sha(plan.astype("<i8").tobytes()))
    npfile(out/"pilot.npz",x=pilot)
    write(out/"manifest.json",dict(queries=files,pilot=digest(out/"pilot.npz"),
          response=j["response"],audit=digest(root/"audit"/"Maze.json")))
    print("stress",digest(out/"manifest.json"))
