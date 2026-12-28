"""Non-neural competitors on exactly the eligible measured histories.

The adaptive kernel weights use ordinary leave-one-station-out residuals,
without a fitted or target-dependent scale. A second procedure integrates
over the 32 finite propagation priors on the original observation geometry.
"""
from functools import lru_cache
import numpy as np
import torch
from .frames import geometry, Public
from .geometry import CORE
from .source import CATALOG
from .propagation import laws
from .continuation import solve,WIDTHS

KINDS=("Zero","Nearest","AKR","Kriging","LawMean","LawBest")


@lru_cache(maxsize=128)
def clean(code):
    return create(code,tuple(range(75)))


def kernel(code,used):
    g=geometry()
    raw=g["xy"][code].astype(float)
    target=g["core"].astype(float)
    idx=np.flatnonzero(used)
    table=[]
    for length in WIDTHS:
        x,loo,var,v=solve(raw[used],target,length,.003)
        W=np.zeros((25,16+25))
        W[idx,:16]=x
        W[idx[:,None],16+idx]=loo
        variance=np.ones(25)
        variance[idx]=v
        table.append((W,variance))
    return tuple(np.stack(a)for a in zip(*table))


def priors(view):
    target=np.asarray([(x+.5,y+.5,t)for t in (-1,0,1,2)for x,y in CORE])
    n=len(view)
    cov=laws(np.vstack([view,target]))
    K=cov[:,:n,:n]+np.eye(n)*.007
    P=np.linalg.inv(K)
    s=P.sum(1,keepdims=True)
    z=s.sum(2,keepdims=True)
    P=P-s.transpose(0,2,1)@s/z
    h,ld=np.linalg.slogdet(K)
    assert (h>0).all()
    l=ld+np.log(z.flatten()/n)
    diff=np.diff(np.eye(64).reshape(4,16,64),axis=0).reshape(48,64)
    return P, l, P@cov[:,:n,n:]@diff.T


def create(code,keep):
    view=CATALOG[code][0].view(CATALOG[code][1])
    keep=np.asarray(keep)
    P,d,A=priors(view[keep].astype(float))
    return P,d,A


def by_prior(x,system):
    P,d,A=system
    u=x-x.mean(1,keepdims=True)
    n=u.shape[1]
    std=np.sqrt(np.mean(u**2,1,keepdims=True)).clip(min=1.e-14)
    h=u/std
    values=np.swapaxes(h@A,0,1)
    q=np.swapaxes(((h@P)*h).sum(2),0,1)
    logits=-.5*(d[None]/n+np.log(np.maximum(q/(n-1.),1.e-7)))
    weights=np.exp((logits-logits.max(1,keepdims=True))*16.)
    weights/=weights.sum(1,keepdims=True)
    a=(values*weights[:,:,None]).sum(1)
    b=values[np.arange(len(h)),logits.argmax(1)]
    return tuple((v*std).reshape(len(h),3,16) for v in (a,b))


def by_radius(delta,code,used):
    # delta has a fixed number of time columns, including a padded zero
    # preceding difference when only the last two timestamps are available.
    W,var=kernel(code,used)
    idx=np.flatnonzero(used)
    n=len(delta)
    u=delta
    m=np.sqrt((u[...,idx]**2).mean((1,2),keepdims=True)).clip(min=1.e-14)
    x=u/m
    w=x[:,None]@W
    residual=w[...,16:]-x[:,None]
    criterion=((residual**2)/var[None,:,None]+np.log(var[None,:,None]))[...,idx].mean((2,3))
    posterior=np.exp(-.5*(criterion-criterion.min(1,keepdims=True))*len(idx))
    posterior/=posterior.sum(1,keepdims=True)
    y=w[:,:,-1,:16]*m
    return (y*posterior[:,:,None]).sum(1),y[np.arange(n),criterion.argmin(1)]


def predict(packet,valid,with_law=True):
    """All fixed-layout comparators. Refactor every distinct missing-site mask."""
    n=len(packet)
    code=np.asarray(packet[:,75],int)
    assert np.all(code==code[0])
    code=code[0]
    l,act=CATALOG[code]
    sites=l.xy(act).astype(float)
    pos=np.asarray(CORE)
    d=np.linalg.norm(pos[:,None]-sites,axis=2)
    out={k:np.zeros((n,3,16),dtype='d')for k in (KINDS if with_law else KINDS[:4])}
    used=valid.reshape(n,l.frames,-1)
    assert np.all(used==used[:,:1])
    x=packet[:,:75].reshape(n,l.frames,-1).astype("d")
    x=np.where(used,x,0.)
    move=np.diff(x[:, -3:],axis=1)/l.step
    gain=1.
    if packet.shape[1]==84:
        move=move/packet[:,79:81,None]
        gain=packet[:,81:84,None]
    lookup=geometry()["order"][code,-1]!=75
    groups,idx=np.unique(used[:, -1],axis=0,return_inverse=True)
    for i,m in enumerate(groups):
        mask=idx.ravel()==i
        assert m.any()
        mat=np.zeros((int(mask.sum()),2,25))
        mat[:,:,lookup]=move[mask]
        ok=np.zeros(25,dtype=bool)
        ok[lookup]=m
        u,v=by_radius(mat,code,ok)
        cell=(d+1.e7*(~m)[None]).argmin(1)
        out["Nearest"][mask]=move[mask,-1][:,cell][:,None]
        out["AKR"][mask]=u[:,None]
        out["Kriging"][mask]=v[:,None]
        if with_law:
            keep=tuple(np.flatnonzero(np.tile(m,l.frames)))
            system=clean(code)if len(keep)==75 else create(code,keep)
            a,b=by_prior(packet[mask,:75][:,keep].astype("d"),system)
            out["LawMean"][mask]=a
            out["LawBest"][mask]=b
    return {k:(v*gain).astype("f")for k,v in out.items()}
