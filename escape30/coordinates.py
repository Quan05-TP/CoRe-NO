"""Transport outcome coordinates between unrelated histories.

The coordinate axes of two query-dependent subspaces live in different
physical frames. The identified quantities are projections onto the
ordered axes and *one* norm for the unpredicted part. No information
about the orientation of the missing component crosses between examples.
"""
import torch
from . import decision as D


def axes(field,basis,owner,floor=1.e-18):
    bands=(field@basis.T)[:,None,:]*owner.T
    v=bands@basis
    r=D.norm(v)
    h=torch.where(r>floor,r,torch.ones_like(r))
    return v/h[...,None]*(r>floor)[...,None],r


def coordinates(x,frame):
    p=(frame*x[:,None]).sum(2)
    res=x-(frame*p[:,:,None]).sum(1)
    return torch.cat([p,D.norm(res)[:,None]],1)


def render(a,frame):
    return (a[:,:-1,None]*frame).sum(1)


def cloud(coef,frame):
    # Absorb any axis which vanishes on the query side into the
    # unresolved norm. Append one orthogonal coordinate instead of
    # manufacturing a completion of the missing observation.
    axes=coef[:,:,:-1]
    live=D.norm(frame)>.5
    missed=D.norm(axes*(~live)[:,None])
    return torch.cat([axes*live[:,None],torch.hypot(missed,coef[:,:,-1])[:,:,None]],2)


def project(g):
    return torch.cat([g[:,:-1],torch.zeros_like(g[:,-1:])],1)


def recover(z,w,b):
    d=z-b[:,None]
    dist=D.norm(d)
    u=d/torch.where(dist>0.,dist,torch.ones_like(dist))[:,:,None]
    grad=project((u*w[:,:,None]).sum(1))
    atom=(w*(dist==0.)).sum(1)
    slope=D.norm(grad)-atom
    pos=slope.clamp_min(0.)
    return grad,atom,slope,pos/(1.+pos)


def objective(z,w,b,a,epsilon):
    gain,distance,threshold=D.frontier(z,w,b,a)
    return gain,distance,threshold,(1.-epsilon)*gain-epsilon*distance


def solve(z,w,b,eps,niter=22):
    # Weiszfeld in achievable coordinates. The dropped component
    # contributes to residuals, likelihood, slope and step length.
    alpha=eps.expand_as(w[:,0])
    a=best=b
    z=torch.cat([z,b[:,None]],1)
    w=torch.cat([w*(1.-alpha[:,None]),alpha[:,None]],1)
    incumbent=D.risk(z,w,a)
    tol=4.*torch.finfo(w.dtype).eps*incumbent[:,None].clamp_min(1.e-26)
    for _ in range(niter):
        d=z-a[:,None]
        r=D.norm(d)
        hit=r<=tol
        mass=(w*hit).sum(1)
        u=w*(~hit)/torch.maximum(r,tol)
        move=project((u[:,:,None]*d).sum(1))
        m=D.norm(move)
        beta=(1.-mass/torch.where(m>0.,m,torch.ones_like(m))).clamp_min(0.)
        zeta=u.sum(1)
        a=a+move*(beta/torch.where(zeta>0.,zeta,torch.ones_like(zeta)))[:,None]
        obj=D.risk(z,w,a)
        best=torch.where((obj<incumbent)[:,None],a,best)
        incumbent=torch.minimum(incumbent,obj)
    g,_,s,_=recover(z,w,best)
    h=D.norm(g)
    grad=g*(s.clamp_min(0.)/torch.where(h>0.,h,torch.ones_like(h)))[:,None]
    gap=(((z-best[:,None])*grad[:,None]).sum(2)).amax(1).clamp_min(0.)
    return best,gap
