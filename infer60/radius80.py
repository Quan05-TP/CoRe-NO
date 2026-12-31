"""Recoverability through a feasible set of joint propagation laws.

An exact support-function calculation for bounded-energy disturbances
with independent ellipsoid budgets per law. The radii arise from a local
working model, not a claim of coverage for unmodelled PDEs.
"""
import numpy as np
import torch
from . import sector80 as sec,flow80 as f

D=torch.double
EPS=1.e-60


def contract(x):return x-x.mean(-1,True)


def norm(x):
    return x.square().mean(-1).clamp_min(EPS).sqrt()


def mass(z):
    return z/z.sum(-1,True).clamp_min(EPS)


def bounds(mu,var,radius):
    # For scalar projections of an ellipsoid, these bounds and the
    # coordinate minimax value are attained, also for a nonconvex union.
    # Leading dimensions are episode, query and candidate.
    d=var.clamp_min(0.).sqrt()*radius[...,None]
    low=(mu-d).amin(-2)
    high=(mu+d).amax(-2)
    return (high+low)*.5,(high-low)*.5


def saddle(mu,r2,it=48):
    # Compute worst-case mean-square risk E ||u - x||^2
    # allowing bounded second moment and a fixed mean. The corresponding
    # radius is an exact minimax expected loss, not a pointwise guarantee.
    starts=mu.new_full(mu.shape[:-1],1./mu.size(-2))
    p=starts
    def mean(p):return (p[...,None]*mu).sum(-2)
    def value(x):return (x[...,None,:]-mu).square().mean(-1)+r2
    for k in range(it):
        a=mean(p)
        loss=value(a)
        b=loss.argmax(-1,True)
        choose=torch.zeros_like(p).scatter(-1,b,1.)
        target=mean(choose)
        gap=loss.amax(-1)-(p*loss).sum(-1)
        step=(gap/(2.*(target-a).square().mean(-1).clamp_min(EPS))).clamp(0.,1.)
        p=p+(choose-p)*step[...,None]
    p=mass(p)
    x=mean(p)
    # The centered variance form avoids subtracting large, nearly
    # equal second moments when candidates agree on the mean.
    final=value(x)
    upper=final.amax(-1)
    lower=(p*final).sum(-1)/p.sum(-1)
    return x,lower,upper,p


def variance(cov,contrast=True):
    if not contrast:return cov.diagonal(dim1=-1,dim2=-2).mean(-1)
    return cov.diagonal(dim1=-1,dim2=-2).mean(-1)-cov.mean((-1,-2))


def minimax(observed,variance,threshold=1.15):
    # Report bounds over the surviving finite candidates only. Include
    # both signs whenever they remain consistent with side deletions.
    # Failure to reject does not establish a model's correctness.
    pred,error,base,var,meta=observed
    cost=norm(error).mean(-1).flatten(-3)
    cut=cost.amin(-1,True)*threshold+.03*norm(base).mean(-1,True)
    keep=cost<=cut
    mu=pred.flatten(-4,-2)
    row=cost.argmin(-1,True)
    q=mu.gather(-2,row[...,None].expand(*row.shape,16))
    u=variance.flatten(-3)
    u00=u.gather(-1,row)
    points=torch.where(keep[...,None],mu,q)
    uncertainty=torch.where(keep,u,u00).clamp_min(0.)
    # Normalize globally per query so that tiny fields are well resolved.
    scale=(points.square().mean(-1)+uncertainty).amax(-1,True).clamp_min(EPS)
    dots=points/scale.sqrt()[...,None]
    y,lo,hi,weights=saddle(dots,uncertainty/scale)
    lower,upper=lo*scale[...,0],hi*scale[...,0]
    sc=scale.sqrt()
    return y*sc,lower,upper,keep.sum(-1),weights


def principal(g,h,q,it=24):
    law=f.bank(g,h.device)
    m,d=f.getxy(h,g)
    fit=law.learn(m,d,it)
    obs=sec.evaluate(law,fit,q)
    out,err,ref,var,meta=obs
    B=norm(f.observe(q,g)[1])
    up=fit[-1][...,0]
    scale=torch.stack((up.expand_as(B),B),-1)
    varq=var[:,None,None]*scale[...,None,None].square()
    return minimax(obs,varq),obs
