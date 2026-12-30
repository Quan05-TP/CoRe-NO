"""Conditional probability that one *fixed* contrast beats another."""
import torch,numpy as np
from scipy.special import stdtr
from . import operator75 as op, shell75 as s


REFERENCES=("Zero","H53","Trace","AKR")


@torch.no_grad()
def probability(g,j,prior,v,pred,ref):
    # Under component k, d · (Y - (pred+ref)/2) is a scalar Student
    # variate. For a tied prediction the strict improvement event is empty.
    b,x,ww,variance=op.infer(g,j,prior,v)
    w=ww["Adaptive"]
    mu=b.response(x)
    out=[]
    main=s.center(pred)
    for other in ref:
        z=s.center(other)
        direction=main-z
        mid=(main+z)*.5
        loc=((mu-mid[...,None,:])*direction[...,None,:]).sum(-1)
        # Quadratic form without materializing query x law x 16 x 16.
        outer=(direction[...,None]*direction[...,None,:]).flatten(-2)
        quad=outer@b.res.flatten(1).T
        spread=(quad.clamp_min(0.)*variance*((b.m-2.)/b.m)).sqrt()
        val=stdtr(b.m,(loc/spread.clamp_min(1.e-100)).cpu().numpy())
        prob=(w*torch.as_tensor(val,device=w.device)).sum(-1).clamp(0.,1.)
        out.append(torch.where(direction.square().sum(-1)>0.,prob,0.))
    return torch.stack(out,-1)
