"""Optimize directed lag coverage with a fixed 16-scalar front."""
import json,time
from pathlib import Path
import numpy as np
from numba import njit
from . import lag as L


def edge_index(pilot,style="raw"):
    q,n=L.requirements(pilot)
    count={}
    for key,weight in zip(q,n):
        h=L.canonical(key,style)
        count[h]=count.get(h,0)+int(weight)
    mapping={p:i for i,p in enumerate(count)}
    g=L.GRID
    a=np.full((len(g),len(g)),-1,np.int32)
    for i,j in zip(*np.where(g[:,None,2]>g[None,:,2])):
        a[i,j]=a[j,i]=mapping.get(L.canonical(g[i]-g[j],style),-1)
    return a,np.array(list(count.values()),dtype=float)


@njit
def chain(start,candidates,a,delta,order,replacements,temp,noise):
    # Positive time lags make a symmetric address pair contribute once.
    size=len(start)
    current=start.copy()
    owner=np.zeros(len(a),np.bool_)
    count=np.zeros(len(delta),np.int32)
    price=0.
    for j in range(size):
        u=current[j]
        owner[u]=True
        for k in range(j):
            h=a[u,current[k]]
            if h>=0:
                price+=delta[h,count[h]]
                count[h]+=1
    best=price
    draft=current.copy()
    for pos in range(len(order)):
        i=order[pos]
        u=current[i]
        v=candidates[replacements[pos]]
        if owner[v]:continue
        score=price
        for j in range(size):
            if j==i:continue
            h=a[u,current[j]]
            if h>=0:
                count[h]-=1
                score-=delta[h,count[h]]
        for j in range(size):
            if j==i:continue
            h=a[v,current[j]]
            if h>=0:
                score+=delta[h,count[h]]
                count[h]+=1
        if score>=price+temp[pos]*noise[pos]:
            current[i]=v
            owner[v]=True
            owner[u]=False
            price=score
            if price>best+1.e-9:
                best=price
                draft=current.copy()
        else:
            for j in range(size):
                if j==i:continue
                h=a[v,current[j]]
                if h>=0:count[h]-=1
                h=a[u,current[j]]
                if h>=0:count[h]+=1
    return best,draft


def search(seed,pilot=L.PILOT,style="raw",base=None,trials=240000,cap=75,power=.20,mincount=1,flex=.12):
    a,n=edge_index(pilot,style)if base is None else base
    allowed=np.flatnonzero(a.max(1)>=0)
    free=np.setdiff1d(allowed,pilot)
    rng=np.random.default_rng(seed)
    start=np.r_[pilot,rng.choice(free,cap-len(pilot),replace=False)]
    j=np.arange(400)
    marginal=np.where(j<mincount,1.,flex/np.maximum(1.,(j-mincount+1.)**2))
    delta=n[:,None]**power*marginal
    pos=rng.integers(len(pilot),cap,trials)
    reveal=rng.integers(len(free),size=trials)
    temp=np.geomspace(1.05,.0015,trials)
    noise=np.log(rng.uniform(size=trials))
    score,loc=chain(start,free,a,delta,pos,reveal,temp,noise)
    assert np.array_equal(loc[:len(pilot)],pilot)and len(set(loc))==cap
    return score,np.r_[pilot,np.sort(loc[len(pilot):])]


def batch(count=12,style="raw",seed=371603,trials=240000,pilot=L.PILOT,**kw):
    base=edge_index(pilot,style)
    configs=[]
    for i in range(count):
        score,idx=search(seed+i,pilot,style,base,trials,**kw)
        stat=L.report(idx,pilot,style)
        configs.append((score,idx,stat))
        print(i,round(score,3),stat["known"],stat["double"],stat["minimum"],flush=True)
    return max(configs,key=lambda z:z[0])


def serial(items,dest):
    docs={k:L.GRID[v].tolist()for k,v in items.items()}
    s=(json.dumps(docs,separators=(",",":"))+"\n").encode()
    if dest.exists():assert dest.read_bytes()==s
    else:dest.write_bytes(s)
