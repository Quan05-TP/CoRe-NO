"""Read one raw field at a time and export external-only prediction views."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


TASKS=("AIR","MSLP","SST","Solid","Acoustic","RB","CFD")
CLIMATE=TASKS[:3]
SIDE=20
CORE=np.zeros((SIDE,SIDE),bool)
CORE[5:15,5:15]=True
SPLITS=("train","val","test")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coarsen(z):
    """Area means of disjoint rectangular cells. No straddling of the mask."""
    if z.ndim!=3 or min(z.shape[-2:])<20:
        raise ValueError("bad field layout")
    out=z.astype("f8")
    for dim in (1,2):
        n=out.shape[dim]
        edge=np.rint(np.linspace(0,n,21)).astype(int)
        if n%4 or edge[5]!=n//4 or edge[15]!=3*n//4:
            raise ValueError("core boundary must be exactly representable")
        counts=np.diff(edge).reshape((1,-1,1) if dim==1 else (1,1,-1))
        out=np.add.reduceat(out,edge[:-1],axis=dim)/counts
    if not np.isfinite(out).all():
        raise ValueError("nonfinite input")
    return out


def sensor(layout):
    if layout=="dense":
        return ~CORE
    if layout!="sparse":
        raise ValueError(layout)
    # Farthest-point coverage among the exact same exterior cell means.
    xy=np.argwhere(~CORE)
    d=np.full(len(xy),1.e6)
    keep=np.zeros_like(CORE)
    for i in range(75):
        j=int(d.argmax())
        keep[tuple(xy[j])]=True
        d=np.minimum(d,((xy-xy[j])**2).sum(1))
    return keep


def inputs(field,mean,scale,layout):
    mask=sensor(layout)
    x=np.zeros((len(field),3,SIDE,SIDE),"f4")
    x[:,0,mask]=((field[:,mask]-mean[mask])/scale).astype("f4")
    x[:,1,mask]=1.
    x[:,2,mask]=1.
    if not np.isfinite(x).all():
        raise ValueError("nonfinite measurements")
    return x


def save(p,**data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("xb") as f:
        np.savez(f,**data)


def prepare(src,out,task):
    seen=set()
    hashes=set()
    meta={}
    for split in SPLITS:
        path=src/f"{task}.{split}.npz"
        with np.load(path,allow_pickle=False) as z:
            raw=z["field"]
            group=z["group"].astype(str)
            if len(raw)!=len(group) or len(set(group))!=len(raw) or seen.intersection(group):
                raise ValueError("repeated object")
            seen.update(group)
            field=coarsen(raw)
        fingerprint={hashlib.sha256(v.tobytes()).digest() for v in field}
        if hashes.intersection(fingerprint):
            raise ValueError("duplicate field crosses split")
        hashes.update(fingerprint)
        if split=="train":
            mean=field.mean(0)
            # Separate per-position mean, with one scalar train-only anomaly scale.
            # Unobserved exterior sites are never needed to fit the scale.
            scale=float(field[:,CORE].var(axis=0).mean()**.5)
            if not np.isfinite(scale) or scale<=0:
                raise ValueError("constant response")
        y=field[:,CORE].astype("f4")
        if split=="test":
            save(out/"labels"/(task+".npz"),group=group,y=y)
        for layout in ("dense","sparse"):
            x=inputs(field,mean,scale,layout)
            data=dict(x=x,group=group)
            if split=="train":
                mu=np.where(CORE|sensor(layout),mean,0)
                data.update(mean=mu.astype("f4"),scale=np.float64(scale))
            if split!="test":
                data["y"]=((field[:,CORE]-mean[CORE])/scale).astype("f4")
            save(out/layout/path.name,**data)
        meta[split]=dict(source=digest(path),shape=list(raw.shape),groups=len(group),
                         unique_fields=len(fingerprint))
    with (out/f"{task}.panel.json").open("x") as w:
        json.dump(meta,w,indent=2)
    print(task,[meta[s]["groups"] for s in SPLITS],flush=True)


def read(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("tasks",nargs="+",choices=TASKS)
    a=p.parse_args()
    for t in a.tasks:
        prepare(a.src,a.out,t)
