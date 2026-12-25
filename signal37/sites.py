"""Matched-cost coarray design with explicit physical location constraints."""
import numpy as np
import json,time
from numba import njit
from . import lag as L,design as D


def prefix(duration=4):
    # The eight pilot stations cost at least two readings each.
    g=L.GRID
    loc=L.GRID[L.PILOT[:8],:2]
    act={tuple(v):i for i,v in enumerate(g)}
    xy=[tuple(p)for p in loc]
    valid=[tuple(v[:2])for v in g if v[2]==0 and tuple(v[:2])not in xy]
    xy+=valid
    return np.array([[act.get((i,j,-t),-1) for t in range(5)]for i,j in xy])


def spatial(seed,style="raw",budget=20,trials=150000,decay=.3):
    # Optimize distinct displacement count first.
    u=prefix()[:,0]
    a,n=D.edge_index(L.PILOT,style)
    req,w=L.requirements()
    count={}
    for i,j,t in req:
        k=L.canonical((i,j,0),style)
        z=L.canonical((-i,-j,0),style)
        b=min(k,z)
        count[b]=count.get(b,0)+1
    table={p:i for i,p in enumerate(count)}
    a=np.full((len(u),len(u)),-1,np.int32)
    for i,p in enumerate(u):
        for j,q in enumerate(u[:i]):
            key=L.GRID[p]-L.GRID[q]
            v=min(L.canonical(key,style),L.canonical(-key,style))
            a[i,j]=a[j,i]=table.get(v,-1)
    assert np.all(np.diag(a)<0)
    rng=np.random.default_rng(seed)
    active=np.arange(8,len(u))
    init=np.r_[np.arange(8),rng.choice(active,budget-8,replace=False)]
    w=np.ones((len(count),400))
    w[:,1:]=decay/np.arange(1,400)**2
    pos=rng.integers(8,budget,trials)
    reveal=rng.integers(0,len(active),trials)
    temp=np.geomspace(.63,.0003,trials)
    noise=np.log(rng.uniform(size=trials))
    score,ix=D.chain(init,active,a,w,pos,reveal,temp,noise)
    return score,np.r_[ix[:8],np.sort(ix[8:])]


def allocate(sites,seed,trials=150000,style="raw",hold=2,extra=0.):
    # Keep two full frames. Optimize the 35 earlier readings on these
    # locations. Include targets only in the spatial index, never in values.
    rng=np.random.default_rng(seed)
    p=prefix()[sites]
    slots=np.r_[p[:,0],p[:,1]]
    if hold>2:slots=np.r_[slots,p[:,2:hold].ravel()]
    assert np.all(slots>=0)
    free=p[:,hold:].ravel()
    free=free[free>=0]
    a,n=D.edge_index(L.PILOT,style)
    j=np.arange(400)
    w=np.where(j==0,1.,.15/np.maximum(1.,j)**2)[None,:]*(n[:,None]**extra)
    pos=rng.integers(len(slots),75,trials)
    reveal=rng.integers(0,len(free),trials)
    temp=np.geomspace(.85,.001,trials)
    noise=np.log(rng.uniform(size=trials))
    start=np.r_[slots,rng.choice(free,75-len(slots),replace=False)]
    score,u=D.chain(start,free,a,w,pos,reveal,temp,noise)
    return score,np.r_[L.PILOT,np.sort(np.setdiff1d(u,L.PILOT))]


def program(dest,seeds=20):
    out={}
    for k,style,hold,budget,decay in (
        ("cover20","raw",2,20,.15),("track20","raw",3,20,.25),
        ("dense20","square",3,20,2.),("cover22","raw",2,22,.1),
        ("cover25","raw",2,25,.05),("dense18","raw",3,18,.35)):
        best=-np.inf
        for i in range(seeds):
            seed=371815+17*i
            _,sites=spatial(seed,style,budget,95000,decay)
            sc,ix=allocate(sites,seed+1,54000,style,hold)
            if sc>best:best=sc;out[k]=ix
        assert len(np.unique(L.GRID[out[k],:2],axis=0))==budget
        r=L.report(out[k])
        print(k,r,L.report(out[k],out[k])["double"],flush=True)
    D.serial(out,dest)
    return out
