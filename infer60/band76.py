"""Learn a transferable correction on exterior blocks without interior labels."""
from functools import lru_cache
import numpy as np,torch
from . import bridge76 as a,layout74 as l,adapt74 as prior

EPS=1.e-28


@lru_cache(None)
def bands(device):
    # Frequency groups do not use a physical length or regime ID.
    d=torch.arange(4,device=device,dtype=torch.double)
    u=(torch.pi/4.*d[:,None]*(d[None,:]+.5)).cos()/2.**.5
    u[0]=.5
    z=torch.kron(u,u)
    r=(d[:,None]**2+d[None]**2).flatten()
    masks=torch.stack((r==0,r==1,(r>1)&(r<=4),r>4)).double()
    return z,masks


def corners(g,h,j,net):
    x,y=l.gather(h,g)
    evidence=torch.stack([torch.stack(a.infer(g,k,x[:,:,k],None),2)for k in range(3)],2)
    bank=evidence.mean(2).unflatten(1,(4,5)).mean(2)
    hold=((bank.sum(1,True)-bank)/3.).repeat_interleave(5,dim=1).unbind(2)
    raw=a.infer(g,j,x[:,:,j],hold)[0]
    base=prior.h53(net,x[:,:,j],g,j)
    return raw,base,y


def weights(raw,base,y,regularizer=2.):
    # Compute Empirical Bayes projection coefficients on exterior transfers.
    # 0 stationary, 1 free level, 2 H53. Zero is implicit.
    d,m=bands(y.device)
    x=torch.stack((raw[...,2,:],raw[...,0,:],base),2)@d.T
    t=y@d.T
    # Scale the objective like an RMS risk, while avoiding division by
    # a tiny sample in the history. Every corner keeps all its five times.
    energy=(t.square()[:, :,None] * m).sum(-1)
    amp=energy.sqrt()
    w=(amp+.25*amp.mean(1,True)).clamp_min(EPS).reciprocal()
    gram=torch.einsum("ntkd,ntld,bd,ntb->nbkl",x,x,m,w)
    cross=torch.einsum("ntkd,ntd,bd,ntb->nbk",x,t,m,w)
    # Flat prior heavily favors transfer of the stationary estimator.
    initial=x.new_tensor([.85,.10,.05]).expand_as(cross)
    den=(w*energy).sum(1).clamp_min(EPS)
    # No amplification when signals disappear. The positive ridge yields
    # strict convexity even when the continuations are nearly collinear.
    lam=regularizer*(den[...,None]+gram.diagonal(dim1=-2,dim2=-1))
    mat=gram+torch.diag_embed(lam)
    rhs=cross+lam*initial
    coef=torch.linalg.solve_ex(mat,rhs[...,None],check_errors=False)[0].squeeze(-1)
    return coef.clamp(-.2,1.1)


def apply(raw,base,coef):
    d,m=bands(raw.device)
    x=torch.stack((raw[...,2,:],raw[...,0,:],base),2)@d.T
    return ((coef.transpose(1,2)@m)[:,None]*x).sum(-2)@d


def project(g,j,h,net,raw,anchor,blend):
    old,ref,y=corners(g,h,j,net)
    soft=weights(old,ref,y,.65)
    hard=weights(old,ref,y,.10)
    safe=weights(old,ref,y,2.)
    soft0=apply(raw,anchor,soft)
    fast=apply(raw,anchor,hard)
    default=apply(raw,anchor,safe)
    # Compare each continuation relative to no change on other corners.
    table=1.-a.rms(a.ctr(y-old[...,2,:])).sum(1)/a.rms(a.ctr(y)).sum(1).clamp_min(EPS)
    trust=((table+.01)*5.).clamp(.0,1.)[:,None,None]
    pred=torch.lerp(.45*blend+.55*soft0,default,trust)
    return torch.stack((pred,soft0,fast,default),-2)
