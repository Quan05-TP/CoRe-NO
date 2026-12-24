"""Sensor selection for an unobserved increment.

Covariance proxies use independent complete simulation histories.
Account separately for ordinary and differential responses. The
identity and measurements of a query do not enter fitting.
"""
from pathlib import Path
import numpy as np
from observatory.h22 import bank as B
from transfer24 import varying as V
from .lattice import sites, check, geometry, PILOT


def trajectory(v,grid):
    # A solver trajectory with 13 historical frames and 2 future frames.
    if v.shape[-3:]!=(15,20,20):
        raise ValueError("incomplete")
    i,j,t=grid.T
    x=v[...,12+t,i,j]
    e=v[...,-1,8:12,8:12]-v[...,-2,8:12,8:12]
    return np.concatenate([x,e.reshape(*v.shape[:-3],16)],-1)


def state(grid,row):
    i,j,t=grid.T
    if row.shape[-3:]!=(13,20,20):
        raise ValueError("history")
    return row[...,12+t,i,j]


def prototype(d,offset,relative=True,ridge=.002):
    # A single conditional covariance update applies to all candidates
    # in this problem. Normalize scales using training traces.
    a=np.asarray(d,dtype=float)
    s=a[:,:-16].std(1).clip(1.e-7)
    if relative:
        w=1./np.maximum(s,.20*np.median(s))
    else:
        w=np.ones(len(a))
    h=(a-offset)*w[:,None]
    h-=h.mean(0)
    c=(h.T@h)/len(a)
    n=len(c)-16
    c[:n,:n].flat[::n+1]+=np.trace(c[:n,:n])/n*ridge
    c/=np.trace(c[-16:,-16:]).clip(1.e-20)
    return c


def conditional(c,j):
    if c[j,j]<=0.:
        raise ArithmeticError("nonpositive pivot")
    col=c[:,j].copy()/np.sqrt(c[j,j])
    c-=np.outer(col,col)


def opportunity(c):
    # Reduction in the total Bayes residual of the best linear
    # predictor under the supplied second moments, given its prefix.
    return (c[:-16,-16:]**2).sum(1)/c.diagonal()[:-16].clip(1.e-20)


def greedy(covs,weights=None,prefix=tuple(range(PILOT)),size=75,adapt=0.):
    w=np.asarray(weights if weights is not None else np.ones(len(covs)),float)
    w/=w.sum()
    z=[c.copy()for c in covs]
    if len(z)!=len(w)or size<=len(prefix):
        raise ValueError("specification")
    chosen=[]
    first=[]
    for k in range(size):
        if k<len(prefix):
            j=int(prefix[k])
        else:
            e=np.array([np.trace(x[-16:,-16:])for x in z])
            merit=np.array([opportunity(x)for x in z])
            # Weights can target a log residual per independent domain.
            values=(w/e.clip(1.e-10)**adapt)@merit
            values[chosen]=-np.inf
            j=int(np.argmax(values))
            first.append(merit[:,j])
        if j in chosen:
            raise ValueError("repeat")
        chosen.append(j)
        for x in z:
            conditional(x,j)
    return np.array(chosen),np.array(first)


def oracle(cov,ids):
    c=cov.copy()
    for j in ids:
        conditional(c,j)
    return np.trace(c[-16:,-16:])


def supervised(z,n,offset=0.,ridge=.005):
    # Independent train/test rows, standard linear score only.
    u,t=z[:n].astype(float),z[n:].astype(float)
    q=u[:,:-16]-offset
    a=q-q.mean(0)
    y=u[:,-16:]-u[:,-16:].mean(0)
    p=np.linalg.solve(a.T@a+np.eye(len(a.T))*ridge*np.sum(a*a)/a.shape[1],a.T@y)
    mu=(t[:,:-16]-offset-q.mean(0))@p+u[:,-16:].mean(0)
    return mu
