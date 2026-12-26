"""Assess design value under unresolved clocks, lengths and directions.

For a particular covariance, residual target variance after measuring
a specified subset is independent of the values yet to arrive. Average
these variances with the posterior *now*, without conditioning on
reports one would have to buy. This ignores future between-model
disagreement, so the design criterion can be wrong.
"""
import numpy as np
import torch
from . import operator_bank as B


def params(device):
    u=B.geometry()
    variants=[u[0][:67],u[0][:71],u[2][:71]]
    with B.limited():
        prefix=[B.prepare(np.r_[z,u[0][75:]],device)for z in variants]
    return prefix


def value(x,theta,arms):
    b,m,power,w,h=B.posterior(x,theta)
    cost=torch.stack([a[4][:,6]for a in arms],1)
    # Remove the arbitrary signal scale. Divide by the same total
    # response variance for every program before taking a square root.
    r=w*power.clamp_min(0.)
    d=(r@m[:,7:8]).clamp_min(1.e-48)
    c=(r@cost/d).clamp_min(0.).sqrt()
    p=w@(m[:,0:1]==1).double()
    f=w@(m[:,0:1]==0).double()
    return c.to(x),p.to(x),f.to(x)


def first(x,prefix,arms):
    c,p,f=value(x,prefix[0],arms)
    diff=c[:,:2].min(1,True).values-c[:,2:].min(1,True).values
    return torch.cat([diff,c-c.mean(1,True)],1),p,f


def second(x,a,reports,prefix,arms):
    # Never evaluate the alternative first group's likelihood on
    # measurements at a different set of sites.
    ret=x.new_empty(len(x),3)
    u=torch.cat([x,reports],1)
    for j in (0,1):
        ix=(a==j).nonzero().flatten()
        if len(ix):
            c,p,f=value(u.index_select(0,ix),prefix[1+j],arms[2*j:2*j+2])
            ret.index_copy_(0,ix,torch.cat([c[:,1:]-c[:,:1],p,f],1))
    return ret.chunk(3,1)
