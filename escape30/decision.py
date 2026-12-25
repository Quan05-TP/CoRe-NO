"""Geometry of reliable decisions under uncertainty in a conditional law.

Tensor operations in this file never pool different queries. A bank
of compatible changes has shape (..., particles, coordinates). The
units in the formulas are Euclidean. RMSE divides every risk by the
same square root of dimension.
"""
import torch


def norm(x):
    return torch.linalg.vector_norm(x,dim=-1)


def risk(z,w,a):
    return (w*norm(z-a[...,None,:])).sum(-1)


def limits(z,w,b):
    """Largest Huber contamination under which *some* move helps.

    The contaminating distribution can change arbitrarily, with no
    bounded support. The result also holds if responses have atoms.
    """
    d=z-b[...,None,:]
    r=norm(d)
    u=d/torch.where(r>0.,r,torch.ones_like(r))[...,None]
    g=(w[...,None]*u).sum(-2)
    p=(w*(r==0.).to(w)).sum(-1)
    slope=norm(g)-p
    pos=slope.clamp_min(0.)
    return g,p,slope,pos/(1.+pos)


def frontier(z,w,b,a):
    """Exact expected advantage and sharp contamination threshold for a."""
    # Rationalize the difference of norms before summing. Small moves
    # would otherwise lose precision against a large common risk.
    d=z-b[...,None,:]
    e=z-a[...,None,:]
    scale=norm(d)+norm(e)
    benefit=((d+e)*(a-b)[...,None,:]).sum(-1)
    gain=(w*benefit/torch.where(scale>0.,scale,torch.ones_like(scale))).sum(-1)
    delta=norm(a-b)
    pos=gain.clamp_min(0.)
    return gain,delta,pos/torch.where(delta>0.,pos+delta,torch.ones_like(delta))


def step(z,w,b,alpha,steps=24,initial=None):
    """Modified Weiszfeld descent for reference b with protective mass.

    The objective is the worst expected *excess* Euclidean loss over
    the Huber neighborhood of the predictive measure. Evaluate every
    step on the unsmoothed objective and keep the best of the path,
    including b. A zero residual means an atom, handled separately.
    """
    alpha=torch.zeros_like(w[...,0])+alpha
    a=b if initial is None else initial
    best=b
    base=risk(z,w,b)
    value=torch.zeros_like(base)
    q=torch.cat((w*(1.-alpha[...,None]),alpha[...,None]),-1)
    u=torch.cat((z,b[...,None,:]),-2)
    scale=(base+norm(a-b)).clamp_min(torch.finfo(w.dtype).tiny**.35)
    eps=scale[...,None]*torch.finfo(w.dtype).eps*4.
    for j in range(steps+1):
        d=u-a[...,None,:]
        r=norm(d)
        improvement=(1.-alpha)*base-(q*r).sum(-1)
        yes=improvement>value
        best=torch.where(yes[...,None],a,best)
        value=torch.where(yes,improvement,value)
        if j==steps:break
        close=r<=eps
        p=(q*close).sum(-1)
        h=q/(torch.maximum(r,eps))*(~close)
        g=(h[...,None]*d).sum(-2)
        s=norm(g)
        gamma=(1.-p/torch.where(s>0.,s,torch.ones_like(s))).clamp_min(0.)
        scaleh=h.sum(-1)
        da=g*(gamma/torch.where(scaleh>0.,scaleh,torch.ones_like(scaleh)))[...,None]
        a=a+da
    return best,value


def gap(z,w,b,a,alpha):
    """A posteriori upper bound on regret from terminating the iteration."""
    alpha=torch.zeros_like(w[...,0])+alpha
    q=torch.cat((w*(1.-alpha[...,None]),alpha[...,None]),-1)
    u=torch.cat((z,b[...,None,:]),-2)
    grad,p,slope,limit=limits(u,q,a)
    d=u-a[...,None,:]
    r=norm(grad)
    f=(slope.clamp_min(0.)/torch.where(r>0.,r,torch.ones_like(r)))[...,None]
    return (((grad*f)[...,None,:]*d).sum(-1)).amax(-1).clamp_min(0.)
