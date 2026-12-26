"""Observation design for a union of uncertain continuation laws.

Compute joint conditional moments of the desired 16-vector and of
the reports a program would purchase. The between-law term rewards
a report only to the extent that differences in the visible values
track differences in the center response.
"""
import numpy as np
import torch
from . import operator_bank as B,dispersion as G


def order(j):
    arms=B.geometry()
    if j==-1:
        # Four columns per group, stored in the order first 0, first 1,
        # second 0, second 1. Every group occurs exactly once.
        u=np.r_[arms[0][:67],arms[0][67:71],arms[2][67:71],
                arms[0][71:75],arms[1][71:75],arms[0][75:]]
        idx=np.array([np.r_[4*a:4*a+4,8+4*b:12+4*b] for a in range(2)for b in range(2)])
        return u,idx,67
    u=np.r_[arms[2*j][:71],arms[0][71:75],arms[1][71:75],arms[0][75:]]
    return u,np.arange(8).reshape(2,4),71


def condition(raw,n,sigma,q):
    # W consists of the future increment and newly purchased values
    # relative to the prefix mean, on which the unknown offset cancels.
    k=len(q)
    p=raw.shape[1]
    assert k==n
    t=p-32-n
    R=np.zeros((16+t,p))
    R[:16,-32:-16]=np.eye(16)
    R[:16,-16:]=-np.eye(16)
    R[16:,:n]=-1./n
    R[16:,n:n+t]=np.eye(t)
    A=raw+np.diag(np.r_[np.full(n+t,sigma**2),np.zeros(32)])
    v=np.linalg.inv(np.linalg.cholesky(q.T@A[:,:n,:n]@q))
    c=R@A
    l=c[:,:,:n]@q@v.transpose(0,2,1)
    covariance=c@R.T-l@l.transpose(0,2,1)
    return l@v,covariance


def prepare(j,theta,device):
    u,ids,n=order(j)
    raw,meta=G.dictionary(u)
    q=theta[0].cpu().numpy()
    m=theta[4].cpu().numpy()
    noise=np.unique(m[:,4])
    assert np.array_equal(m[:,:4],np.tile(meta,(len(noise),1)))
    result=[condition(raw,n,s,q) for s in noise]
    h,cov=[np.concatenate(v)for v in zip(*result)]
    remain=np.trace(cov[:,:16,:16],axis1=1,axis2=2)
    np.testing.assert_allclose(m[:,6],remain,rtol=1.e-7,atol=1.e-8)
    def save(v):return torch.tensor(np.ascontiguousarray(v),device=device)
    return (save(h.transpose(2,0,1).reshape(n-1,-1)),save(cov.flatten().reshape(len(m),-1)),
            save(ids),save(np.eye(ids.shape[1])))


def params(prefix,device):
    with B.limited():
        return [prepare(i-1,t,device)for i,t in enumerate(prefix)]


def moments(x,theta,conditioned):
    b,m,power,w,_=B.posterior(x,theta)
    h,cov,ids,eye=conditioned
    # With Jeffreys prior on scale and d contrasts the integrated
    # variance is the observed quadratic form divided by d-2.
    mass=w*power.clamp_min(0.)/(b.shape[1]-2)
    side=int(cov.shape[-1]**.5)
    within=(mass@cov).reshape(len(x),side,side)
    s=within.shape[-1]
    mu=(b@h).view(len(x),w.shape[1],s)
    y=w[:,None].bmm(mu)
    u=mu-y
    between=(w[:,:,None]*u).transpose(1,2).bmm(u)
    p=w@(m[:,:1]==1).double()
    return within,between,p,mass@m[:,7:8]


def expected(v,ids,eye,scale):
    # Error covariance of the optimal affine action conditioned
    # on buying the listed reports, one row for each program.
    c=v[:,:16,16:][:,:,ids].transpose(1,2)
    g=v[:,16:,16:][:,ids[:,:,None],ids[:,None,:]]
    g=.5*(g+g.transpose(-1,-2))
    size=g.diagonal(dim1=-1,dim2=-2).mean(-1,True).unsqueeze(-1)
    eps=1.e-7*size.clamp_min(1.e-55)
    chol,flag=torch.linalg.cholesky_ex(g+eps*eye)
    z=torch.linalg.solve_triangular(chol,c.transpose(-1,-2),upper=False)
    decrease=z.square().sum((-1,-2))
    base=v[:,:16,:16].diagonal(dim1=-1,dim2=-2).sum(1,True)
    value=((base-decrease).clamp_min(0.)/scale.clamp_min(1.e-50)).sqrt()
    return value.masked_fill(flag!=0,float('nan'))


def value(x,theta,t,variant="full"):
    a,b,p,s=moments(x,theta,t)
    if variant=="within":b=b*0.
    if variant=="amplified":b=b*4.
    return expected(a+b,t[2],t[3],s).to(x),p.to(x)


def first(x,prefix,terms,variant):
    c,p=value(x,prefix[0],terms[0],variant)
    d=c[:,:2].min(1,True).values-c[:,2:].min(1,True).values
    return torch.cat([d,c-c.mean(1,True)],1),p


def second(x,a,first,prefix,terms,variant):
    out=x.new_empty(len(x),2)
    z=torch.cat([x,first],1)
    for j in (0,1):
        ix=(a==j).nonzero().flatten()
        if len(ix):
            c,p=value(z.index_select(0,ix),prefix[1+j],terms[1+j],variant)
            out.index_copy_(0,ix,torch.cat([c[:,1:]-c[:,:1],p],1))
    return out.split(1,1)
