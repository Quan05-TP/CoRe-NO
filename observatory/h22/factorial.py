"""Measurements of finite-factor recovery on independent four-cell blocks.

The signed factorial transform is unitary. Energy shares sum to one.
Any mean-zero contrast has an identifiable optimal single-case readout
up to a constant on each connected component of the resampling graph.
"""
from pathlib import Path
import json,sys,math
import numpy as np
from . import blocks,bank as B

H=.5*np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1.]])
LABELS=("common","medium","source","joint")

def contrast(a):
    if len(a)%4:raise ValueError("incomplete block")
    return H@a.reshape(-1,4,a.shape[-1])

def energy(a):
    return (contrast(a)**2).mean((0,2))

def shares(a):
    m=energy(a)
    return m/m.sum()

def performance(target,estimate):
    # Signed contrast skill, including both correlation and calibration.
    a,b=contrast(target),contrast(estimate)
    mean=lambda x:x.mean((0,2))
    v,w,z=mean(a*a),mean(b*b),mean(a*b)
    return dict(skill=(2*z-w)/v,cosine=z/np.sqrt((v*w).clip(1.e-40)),size=np.sqrt(w/v),
                ratio=v/v.sum())

def replica(a,b):
    # Given two independent replicas for each treatment level, remove
    # measurement noise by cross-checking corresponding contrast signs.
    return (contrast(a)*contrast(b)).mean((0,2))

def face(a):
    # Distances one through five. Average over orientations after squaring.
    x=a.reshape(len(a),5,10,10)
    sides=[x,x[:,:,::-1],x.swapaxes(-1,-2),x.swapaxes(-1,-2)[:,:,::-1]]
    return np.stack(sides,axis=-1)[:,:,:5]

def patches(u):
    a=face(u)
    return np.stack([shares(a[:,:,j].reshape(len(u),-1))for j in range(5)])

def estimates(root,name,mode,key="fit",n=48):
    fs=blocks.access(root,name,key)[:n]
    if len(fs)<n:raise ValueError("need complete batches")
    raw=[blocks.load(f)for f in fs]
    x=np.vstack([d["x"]for d in raw])
    u=np.vstack([d["d"]for d in raw]).astype("f8")
    z,y,s=B.split(B.select(x,mode))
    hold=B.rms(y)
    compare=[shares(q) for q in (x[:,B.geometry(mode)[1]],z,y,y/s[:,None])]
    return dict(files=n,rows=len(z),exterior=np.median(s),hold=np.median(hold),
                shares=dict(zip(("raw","observed","response","normalized"),compare)),
                depths=patches(u),observed_change=np.median(B.rms(z[:,:8]-z[:,8:16])))

def dump(path,result):
    def array(a):
        if isinstance(a,np.ndarray):return a.tolist()
        raise ValueError(type(a))
    path.write_text(json.dumps(result,default=array,indent=2,allow_nan=False)+"\n",encoding="utf8")

def produce(root,out):
    counts=(48,48,48,16)
    obj={}
    for name,n in zip(("strata","bumps","bumpforce","slab"),counts):
        obj[name]={}
        for mode in B.MODES:
            info=estimates(root,name,mode,n=n)
            print(name,mode,len(info["depths"]),np.round(info["shares"]["observed"],4),np.round(info["shares"]["response"],4),flush=True)
            obj[name][mode]=info
    dump(out,obj)

if __name__=="__main__":produce(*map(Path,sys.argv[1:]))
