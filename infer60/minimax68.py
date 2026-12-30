"""Worst conditional quadratic risk and explicit numerical certificates.

Type means and covariances on (candidate readings, target). At inference
a linearized decoder is conditioned on the actual pilot. Targets in this
module are random variables described by the hypothesized conditional law.
No assay field or experiment metadata is used here.
"""
import torch


def solution(mean,cov,q,k,ridge):
    r=mean.shape[-1]-k
    m=(q[...,None]*mean).sum(-2)
    d=mean-m.unsqueeze(-2)
    t=(q[...,None,None]*(cov+d.unsqueeze(-1)*d.unsqueeze(-2))).sum(-3)
    a=t[...,:k,:k]+ridge*torch.eye(k,dtype=t.dtype,device=t.device)
    b=t[...,k:,:k]
    c=t[...,k:,k:]
    op=torch.linalg.solve(a,b.transpose(-1,-2)).transpose(-1,-2)
    const=m[...,k:]-(op@m[...,:k,None]).squeeze(-1)
    low=(c-op@b.transpose(-1,-2)).diagonal(dim1=-2,dim2=-1).mean(-1)
    eye=torch.eye(r,dtype=t.dtype,device=t.device).expand(*op.shape[:-2],r,r)
    s=torch.cat((-op,eye),-1)
    err=mean@s.transpose(-1,-2)-const.unsqueeze(-2)
    # All type risks at the same action, including the common ridge cost.
    loss=((s.unsqueeze(-3)@cov)*s.unsqueeze(-3)).sum((-1,-2))+err.square().sum(-1)
    loss=(loss+ridge*op.square().sum((-1,-2)).unsqueeze(-1))/r
    return low,loss,op,const


def defend(mean,cov,nominal,k,ridge=.005,eta=.2,steps=16):
    """q=(1-eta)*nominal+eta*v where v ranges over the simplex.

    Frank-Wolfe exploits the extreme point with largest type loss. Return
    the best actual upper bound, the best lower bound, and the rule that
    attains the upper bound. No hypothesis that all iterates improve.
    """
    assert steps>=1 and ridge>0. and 0.<=eta<=1.
    assert 0<k<mean.shape[-1] and nominal.shape==mean.shape[:-1]
    assert cov.shape==(*mean.shape,mean.shape[-1])
    q=nominal
    base=(1.-eta)*nominal
    for j in range(steps):
        v,z,op,offset=solution(mean,cov,q,k,ridge)
        cost,ix=z.max(-1)
        upper=(base*z).sum(-1)+eta*cost
        if j==0:
            lo,hi,a,b,w=v,upper,op,offset,q
        else:
            win=upper<hi
            a=torch.where(win[...,None,None],op,a)
            b=torch.where(win[...,None],offset,b)
            w=torch.where(win[...,None],q,w)
            lo,hi=torch.maximum(lo,v),torch.minimum(hi,upper)
        e=base.scatter_add(-1,ix.unsqueeze(-1),torch.full_like(ix.unsqueeze(-1),eta,dtype=mean.dtype))
        # A half step on the second iteration resolves an exact tie
        # between opposing extreme types before subsequent diminishing steps.
        step=1. if j==0 else 2./(j+3)
        q=q+step*(e-q)
    return lo,hi,a,b,w
