"""Batched contraction of the posterior over wave and null propagation laws."""
import numpy as np
import torch
from design43 import designs as D,laboratory as L
from . import coherence as C, dispersion as G


def geometry():
    xyz=L.geometry(L.rolls.Layer(13000.,.005,"cpu")).cpu().numpy()
    return [np.r_[xyz[:67],xyz[67+v],xyz[355:]] for v in D.table()]


def prepare(xyz,device,which="band"):
    from . import transport
    builder=transport.dictionary if which in ('sweep','fine')else G.dictionary
    q,m,h,g=C.factors(xyz,which,builder=builder,variance=True)
    i,j=np.triu_indices(len(q)-1)
    tri=g[:,i,j]*(1.+(i!=j))
    def save(t):return torch.tensor(np.ascontiguousarray(t),device=device)
    return (save(q),save(i),save(j),save(tri.T),save(m),save(G.logprior(m)),
            save(h.transpose(2,0,1).reshape(-1,16)))


def limited():
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(1)
    except ImportError:
        from contextlib import nullcontext
        return nullcontext()


def bank(device,which="band"):
    with limited():
        return [prepare(x,device,which)for x in geometry()]


def posterior(x,params,temperature=3.):
    q,i,j,precision,m,lp,h=params
    a=x.double()
    b=(a-a[:,:1])@q
    power=(b.index_select(1,i)*b.index_select(1,j))@precision
    cost=.5*((q.shape[1])*power.clamp_min(1.e-60).log()+m[:,5])
    w=(lp-cost/temperature).softmax(1)
    return b,m,power,w,h


def features(x,params,temperature=3.):
    b,m,power,w,h=posterior(x,params,temperature)
    family=(m[:,0:1]==1).double()
    k=m[:,1:2]
    hz=m[:,2:3]
    null=(m[:,0:1]==0).double()
    p=w@family
    conf=torch.cat([p,w@null,w@(family*k),w@(family*hz),
                    w@(family*(k>=1.5)),w@m[:,4:5]],1)
    diffuse=w*family.T
    def expect(s):
        return (b[:,:,None]*s[:,None,:]).flatten(1)@h
    pred=expect(w)
    wave=expect(diffuse)/p.clamp_min(1.e-20)
    return torch.cat([pred,wave,conf],1).to(x)


def solve(x,arms,params,temperature=3.):
    data=x.new_empty(len(x),38)
    for j,param in enumerate(params):
        keys=(arms==j).nonzero().flatten()
        if len(keys):
            v=features(x.index_select(0,keys),param,temperature)
            data.index_copy_(0,keys,v)
    return data.split([16,16,6],1)
