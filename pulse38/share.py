"""Development-only check for shared source enrichment.

H31 and earlier held flow families in HOLD must never enter these blocks.
The 'replicas' are new signs, offsets and units only, not new trajectories.
Give every tested reader exactly the same access.
"""
import numpy as np
import torch
from . import development


HOLD=("H28PIV","H29Roll","H30Cube","H30AFiD","H28DEIM","H27Spectral")
CLASSES=(
    ("H27Periodic","H28Periodic","H29Periodic","H30Periodic",
     "H28Wave-Gauss","H29Wave-Gauss","H30Wave-Gauss",
     "H28Wave-Layer","H29Wave-Layer","H30Wave-Layer"),
    ("H27Hamburg","H27Maze","H28Maze","H29DevitoIn","H29DevitoOut","H30Devito"),
    ("H30Mantle1","H30Mantle2","H27Infrared"))


def blocks(a,keys,size,gen,bounded=False):
    x,y,k=a
    assert x.shape==(len(y),75) and y.shape==(len(x),160)
    chosen=gen.integers(len(keys),size=size*4)
    idx=np.empty(len(chosen),dtype=int)
    for i,key in enumerate(keys):
        assert key not in HOLD and not key.startswith("H31")
        sel=np.flatnonzero(k==key)
        assert len(sel)>0
        idx[chosen==i]=gen.choice(sel,int((chosen==i).sum()))
    take=x[idx].astype(float)
    scale=gen.choice([-1.,1.],len(idx))*np.exp(gen.uniform(-3.8,-1.8,len(idx)))
    denom=take.std(1)
    if bounded:
        # Joint scale on training pairs only. No test-time use of y.
        denom=np.maximum(denom,np.mean(y[idx].astype(float)**2,1)**.5/4.)
    scale/=np.maximum(denom,1.e-9)
    levels=(take-take.mean(1,keepdims=True))*scale[:,None]
    levels+=gen.uniform(-.1,.8,len(idx))[:,None]
    v=np.concatenate([levels,y[idx]*scale[:,None]],axis=1)
    assert np.isfinite(v).all()
    return v.astype('f4').reshape(-1,4,235)


def mix(bank,work,bounded=False):
    archive=development.load(work/"development.npz")
    r=np.random.default_rng(3801129)
    joined=[]
    for z,keys in zip(bank,CLASSES):
        add=torch.cat([torch.as_tensor(blocks(archive,keys,min(1024,len(z)//4-i),r,bounded),
                    device=z.device)for i in range(0,len(z)//4,1024)])
        order=torch.as_tensor(r.permutation(len(z)+len(add)),device=z.device)
        joined.append(torch.cat([z,add]).index_select(0,order))
    return joined


def limited(bank,work):
    return mix(bank,work,True)
