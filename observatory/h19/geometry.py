"""Two observed arrays at real lags. Each arc is 75 readings from outside."""
import numpy as np
from ..h15 import reader,plans

PLANS=("Twelve","Thermal1Now")
LONG=reader.geometry("FourHybrid").copy()
LONG[:,2]=np.array([{-24:-12,-16:-8,-8:-4}.get(t,t)for t in LONG[:,2]])
if "Twelve"in plans.MENU and not np.array_equal(plans.MENU["Twelve"],LONG):
    raise ValueError("conflicting layouts")
plans.MENU["Twelve"]=LONG
PLACES={k:reader.geometry(k).copy()for k in PLANS}
for k,r in PLACES.items():
    if r.shape!=(75,3)or len(np.unique(r,axis=0))!=75:raise ValueError(k)
    if not (-12<=r[:,2].min()<=r[:,2].max()<=0):raise ValueError("future")
    if np.any(np.all((r[:,:2]>=5)&(r[:,:2]<15),axis=1)):raise ValueError("hidden")
    if not np.array_equal(r[:16],LONG[:16]):raise ValueError("pilot")
    r.flags.writeable=False
LAGS=tuple(sorted({-int(t) for q in PLACES.values() for t in q[:,2]},reverse=True))

def histories(frames):
    vals={}
    if frames.shape[-3:]!=(13,20,20):raise ValueError("13 frames, cutoff last")
    for k,g in PLACES.items():
        x,z,t=g.T
        vals[k]=frames[...,t+12,x,z]
    return vals

def gather(frames):
    import torch
    d={}
    for name in PLANS:
        x,z,t=PLACES[name].T
        pos=list(frames)
        j=[pos.index(-int(t0))for t0 in t]
        d[name]=torch.stack(list(frames.values()),1)[:,j,x.copy(),z.copy()]
    d["y"]=(frames[-2]-frames[-1])[:,8:12,8:12].flatten(1)
    d["hidden"]=torch.stack([(frames[i-1]-frames[i])[:,5:15,5:15]for i in (4,2,1,0,-1)],1)
    return d
