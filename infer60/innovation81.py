"""Conditional innovations for an unknown dynamic field.

First solve the spatial problem for the actual gap. Then regress only
the remaining ambiguity on exterior time innovations. Compute both
residuals under strict corner deletion, including residualization of the
dynamic channels against the observed increment. Historical proxy labels
are external to the requested region.
"""
from functools import lru_cache
import numpy as np
import torch
from reach53.frames import frames
from . import generator81 as gen,network80 as n,shell75 as s
from . import cov79 as cv,layout74 as l,flow80 as f,chart81 as ch
from . import adapt74 as a
from .design80 import ctr,rms

D=torch.double
EPS=1.e-60
FEATURES=("Current","Past","Curvature","Midpoint","RawMid","Pair","Triplet")
LAM=(.005,.055,.42,3.)


def dot(a,b):
    return (a*b).mean(-1)


def zero_mean(x):
    return x-x.mean(-1,True)


def scale(x):
    return rms(x)[...,None]


def unit(x):
    return x/scale(x)


@lru_cache(None)
def chart(g,device):
    p=ch.table(g)
    assert np.all(p[:,:33]<33)and np.all(p[:,:9]<9)
    return [torch.tensor(q,device=device)for q in
            (p[:,:9],p[:,:33],p[:,81:]-81,np.argsort(p[:,81:]-81))]


def normalize(q,g):
    # Units for increments and midpoints estimated separately, using
    # only their own measured coordinates. A weak floor stabilizes
    # near-static examples without setting their directions to zero.
    m,d=gen.packet(q,g)
    lag=q[...,9:18].double()-q[...,:9].double()
    cur=ctr(d)
    old=ctr(lag)
    lev=ctr(m)
    acc=ctr(d[...,:9])-old
    r=scale(cur)+.015*scale(old)+.015*scale(d)
    w=scale(lev)+.01*r
    u=scale(old)+.015*r
    return cur/r,lev/w,old/u,acc/(.05*r+scale(acc)),r


def rot(t,ix):
    return t[...,ix]


def base(h,q,g):
    law=cv.bank(g,h.device)
    x,y=l.gather(h,g)
    x=x[:,:,0]
    p=law.support(h)
    past=((p.sum(1,True)-p)/3.).repeat_interleave(5,1)
    now=p.mean(1,True)
    hist=law.predict(0,x,past)
    cur=law.predict(0,q,now)
    # Nested deletion. A donor residual for testing corner k must not
    # use corner k even through the initial spatial estimator.
    drop=f.leave(x)
    hist2=[]
    for u in range(4):
        sel=[j for j in range(4)if j!=u]
        multi=p[:,sel]
        signal=((multi.sum(1,True)-multi)/2.).repeat_interleave(5,1)
        hist2.append(law.predict(0,drop[:,u],signal))
    return x,y,hist,cur,torch.stack(hist2,1)


def views(z,v,r,g):
    s9,s33,s16,b16=chart(g,z[0].device)
    d,m,p,t,_=z
    delta=rot(d,s33)
    mid=rot(m,s33)
    lag=rot(p,s9)
    acc=rot(t,s9)
    def smooth(x):
        return x*(1./(1.+.1*rms(x).square()).sqrt())[...,None]
    out=rot(smooth(ctr(v)/r),s16)
    return delta,mid,lag,acc,out


def kernel(x,eta):
    # Flat covariance of the empirical orbit. Divide by feature count
    # so the common regularizer has a stable scale.
    return (x@eta.transpose(-1,-2))/x.size(-1)


def project(Z,B,c):
    # Whitening of known increments before any novel observation can
    # be credited with explaining the remaining error.
    G=kernel(Z.transpose(-1,-2),Z.transpose(-1,-2))
    H=kernel(Z.transpose(-1,-2),B.transpose(-1,-2))
    I=torch.eye(Z.size(-1),device=Z.device,dtype=D)
    L,ok=torch.linalg.cholesky_ex(f.plus(G)+I*c)
    T=torch.cholesky_solve(H,L)
    return T


def solve(X,Y,U):
    # Primal regularized regression, keeping numerator and denominator
    # in the same scale even when all columns are weak.
    n=X.size(-2)
    x=X.transpose(-1,-2)
    G=(x@X)/n
    H=(x@Y)/n
    eye=torch.eye(X.shape[-1],device=X.device,dtype=D)
    l=X.new_tensor(LAM)
    M=G.unsqueeze(-3)+l[:,None,None]*eye
    L,ok=torch.linalg.cholesky_ex(f.plus(M))
    w=torch.cholesky_solve(H.unsqueeze(-3).expand(*M.shape[:-1],Y.size(-1)),L)
    return U.unsqueeze(-3)@w


def infer(train,query):
    # Leading [batch, optional fold, orbit sample, channel].
    d,m,p,t,y=train
    D0,M,P,T,z=query
    n=33
    raw=torch.cat((m,p,t),-1)
    allq=torch.cat((M,P,T),-1)
    beta=project(d,raw,.06)
    a,b,c=(raw-d@beta).split((33,9,9),-1)
    A,B,C=(allq-D0@beta).split((33,9,9),-1)
    samples=[(d,D0),(b,B),(c,C),(a,A),(m,M),(torch.cat((a,b),-1),torch.cat((A,B),-1)),
             (torch.cat((a,b,c),-1),torch.cat((A,B,C),-1))]
    out=[solve(x,y,u).transpose(-3,-2)for x,u in samples]
    return torch.stack(out,-3)


def apply(x,y,old,q,now,g):
    z=normalize(x,g)
    u=normalize(q,g)
    # y is the actual exterior label, old is its cross-fitted baseline.
    train=views(z,y-old,z[-1],g)
    test=views(u,now,u[-1],g)
    a=[t.flatten(-3,-2)for t in train]
    b=[t.flatten(-3,-2)for t in test]
    delta=infer(a,b).unflatten(-4,(q.size(-2),8))
    revert=chart(g,q.device)[-1]
    k=delta.ndim
    order=revert.view(*(1,)*(k-4),8,1,1,16).expand_as(delta)
    shift=delta.gather(-1,order).mean(-4)
    amp=u[-1][...,None,None,:]
    return shift*amp


def bank(h,q,g,idx=0):
    x,y,h0,q0,hh=base(h,q,g)
    previous=apply(f.leave(x),f.leave(y),hh[...,idx,:],
                   x.unflatten(1,(4,5)),h0[...,idx,:].unflatten(1,(4,5)),g)
    latest=apply(x,y,h0[...,idx,:],q,q0[...,idx,:],g)
    return previous.flatten(1,2),latest,h0,q0,ctr(y)


def replay(support,q,g,idx=0):
    past,cur,h,q0,y=bank(support,q,g,idx)
    # Cost of adding or subtracting the correction, and a partial step.
    # Neither sign is selected with the aid of any test outcomes.
    scale=rms(y).sum(1).clamp_min(1.e-30)
    history=h[...,idx,:]
    ref=q0[...,idx,:]
    target=y-history
    costs=rms(past-target[:,:,None,None]).sum(1)/scale[:,None,None]
    avg=rms(target).sum(1)/scale
    def weights(z):
        return (-14.*(z+.05).log()).softmax(-1)
    pair=(cur*weights(costs)[:,None,...,None]).sum(-2)
    gate=weights(torch.cat((costs.flatten(1),avg[:,None]),-1))
    proxy=(cur.flatten(2,3)*gate[:,None,:-1,None]).sum(-2)
    use=weights(torch.stack((costs.amin(-1),avg[:,None].expand_as(costs[...,0])),-1))[...,0]
    adapt=pair*use[:,None,:,None]
    t=ref[:,:,None,:]
    return torch.cat((t,t+pair,t+adapt,t-pair,t+.3*pair,t+proxy[:,:,None],q0),-2),(
        cur,costs,avg,ref,past,h,gate)


if __name__=="__main__":
    raise SystemExit("Use infer60.innovation_dev81")
