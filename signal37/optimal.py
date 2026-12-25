"""Geometry-only designs for response and residual uncertainty.

This script computes instrument addresses. It never reads a field value.
"""
import numpy as np
from . import lag as L,design as D,identify as J,sites as S


def full(front=L.PILOT):
    cross=J.cross(L.CORE,L.GRID[front])
    risk=J.contrast()
    group=list(dict.fromkeys(list(cross)+list(risk)))
    group.remove((0,0,0))
    index={d:j for j,d in enumerate(group)}
    g=L.GRID
    a=np.full((len(g),len(g)),-1,np.int32)
    for i,p in enumerate(g):
        for j,q in enumerate(g[:i]):
            a[i,j]=a[j,i]=index.get(J.anti(p-q),-1)
    w=[len(cross.get(d,()))+.25*len(risk.get(d,()))for d in group]
    return a,np.asarray(w)


def station(seed,budget,trials=110000,decay=.1):
    p=S.prefix()
    u=p[:,0]
    cross=J.cross(L.CORE,L.GRID[L.PILOT])
    risk=J.contrast()
    dirs={J.anti((i,j,0))for i,j,t in list(cross)+list(risk)}-{(0,0,0)}
    tokens={k:i for i,k in enumerate(sorted(dirs))}
    a=np.full((len(u),len(u)),-1,np.int32)
    for i,v in enumerate(u):
        for j,w in enumerate(u[:i]):
            a[i,j]=a[j,i]=tokens.get(J.anti(L.GRID[v]-L.GRID[w]),-1)
    rng=np.random.default_rng(seed)
    active=np.arange(8,len(u))
    init=np.r_[np.arange(8),rng.choice(active,budget-8,replace=False)]
    gain=np.ones((len(tokens),400))
    gain[:,1:]=decay/np.arange(1,400)**2
    pos=rng.integers(8,budget,trials)
    reveal=rng.integers(0,len(active),trials)
    temp=np.geomspace(.7,.0005,trials)
    score,ix=D.chain(init,active,a,gain,pos,reveal,temp,np.log(rng.uniform(size=trials)))
    return score,p[np.r_[ix[:8],np.sort(ix[8:])]]


def solve(seed,sites,base,trials=90000,hold=2,flex=.029):
    rng=np.random.default_rng(seed)
    start=np.r_[L.PILOT,np.setdiff1d(sites[:,:hold].ravel(),L.PILOT)]
    free=np.setdiff1d(sites[sites>=0],start)
    assert start.min()>=0
    a,n=base
    delta=np.ones((len(n),400))
    delta[:,1:]=flex/np.arange(1,400)**2
    cfg=np.r_[start,rng.choice(free,75-len(start),replace=False)]
    pos=rng.integers(len(start),75,trials)
    reveal=rng.integers(0,len(free),trials)
    temp=np.geomspace(.87,.00035,trials)
    score,ix=D.chain(cfg,free,a,delta,pos,reveal,temp,np.log(rng.uniform(size=trials)))
    return score,np.r_[L.PILOT,np.sort(ix[16:])]


def build(dest,count=35):
    base=full()
    assert len(base[1])==361
    plans={}
    for budget in (23,24,25,26,28,30,68):
        opt=(-1.e9,-1.)
        for i in range(count):
            seed=372381+i
            u=station(seed,budget,78000,.045)[1] if budget<68 else S.prefix()
            score,ix=solve(seed,u,base,hold=2 if budget<30 else 0)
            stat=J.measure(ix)
            key=(-stat["unionMissing"],score)
            if key>opt:
                opt=key
                save=ix
                print(budget,i,*key,stat["rank"],stat["riskMissing"],flush=True)
        plans["risk"+str(budget)]=save
        print("best",budget,J.measure(save),flush=True)
    D.serial(plans,dest)
    return plans
