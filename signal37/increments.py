"""Match differences of consecutive readings without subtracting static covariances."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
from . import lag as L,identify as J,sites as S,design as D


def operators():
    g=L.GRID[L.PILOT[:8],:2]
    q=L.CORE[::2,:2]
    cross={}
    for i,p in enumerate(q):
        for j,v in enumerate(g):cross.setdefault((*map(int,p-v),2),[]).append((i,j))
    risk={}
    for i,p in enumerate(q):
        for j,u in enumerate(q[:i]):
            risk.setdefault(J.anti((*map(int,p-u),0)),[]).append((i,j))
    assert len(cross)==96 and len(risk)==24
    return cross,risk


def observed(loc):
    table={tuple(t):j for j,t in enumerate(loc)}
    out=[]
    for i,p in enumerate(loc):
        k=tuple(p-[0,0,1])
        if k in table:out.append((i,table[k]))
    p=np.asarray(out,dtype=int).reshape(-1,2)
    return p,J.pairs(loc[p[:,0]])


def stats(ix):
    x=L.GRID[ix]
    p,k=observed(x)
    c,r=operators()
    h=np.array([len(k.get(d,()))for d in c])
    return dict(locations=len(np.unique(x[:,:2],axis=0)),deltas=len(p),
        cross=int((h>0).sum()),risk=len(set(k)&set(r)),
        hits=int(h.sum()),twice=int((h>=2).sum()),worst=int(h.min()))


def base(extra=1.):
    pref=S.prefix()
    t=np.r_[pref[:,0],pref[:,2]]
    coords=L.GRID[t]
    c,r=operators()
    tokens=list(c)+list(r)
    index={k:i for i,k in enumerate(tokens)}
    a=np.full((len(t),len(t)),-1,np.int32)
    for i,v in enumerate(coords):
        for j,u in enumerate(coords[:i]):
            h=J.anti(v-u)
            a[i,j]=a[j,i]=index.get(h,-1)
    return a,np.array([1.]*len(c)+[extra]*len(r)),pref


def schedule(s,b,steps=110000,cap=37,flex=.019,minimum=1):
    a,w,p=b
    rng=np.random.default_rng(s)
    active=np.arange(8,len(a))
    init=np.r_[np.arange(8),rng.choice(active,cap-8,replace=False)]
    q=np.arange(400)
    dw=np.where(q<minimum,1.,flex/np.maximum(q-minimum+1,1)**2)
    d=dw[None]*w[:,None]
    pos=rng.integers(8,cap,steps)
    choice=rng.integers(0,len(active),steps)
    temp=np.geomspace(.86,.0004,steps)
    score,ix=D.chain(init,active,a,d,pos,choice,temp,np.log(rng.uniform(size=steps)))
    pairs=np.r_[p[:,:2],p[:,2:4]][ix].ravel()
    assert len(set(pairs))==2*cap
    free=np.setdiff1d(np.arange(len(L.GRID)),pairs)
    # One extra reading. Favor a longer track and more close lags.
    best=(-1,)*4
    for j in free:
        pos=np.r_[pairs,j]
        t=L.GRID[pos]
        if not np.any((t[:-1,:2]==t[-1,:2]).all(1)):continue
        if not np.any((abs(t[:-1,2]-t[-1,2])==1)&(t[:-1,:2]==t[-1,:2]).all(1)):continue
        stat=stats(pos)
        z=(stat["cross"]+stat["risk"],stat["cross"],stat["twice"],stat["deltas"])
        if z>best:
            best=z
            chosen=pos
    out=np.r_[L.PILOT,np.sort(np.setdiff1d(chosen,L.PILOT))]
    return score,out


def build(dest,count=18):
    plans={}
    for k,penalty,flex,m in (("dJoint",1.,.01,1),("dPilot",.04,.017,1),
                             ("dRepeat",.37,.03,2)):
        opt=-np.inf
        b=base(penalty)
        for j in range(count):
            val,ix=schedule(372910+j,b,flex=flex,minimum=m)
            if val>opt:
                opt=val
                plans[k]=ix
                print(k,j,val,stats(ix),flush=True)
    D.serial(plans,dest)
    return plans
