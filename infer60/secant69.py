"""Learn signed response maps on the measured exterior, one problem at a time.

No names, times on the test calendar, physical coefficients, or test labels.
Each exterior operator uses 32 small patches. No query-to-query products.
Folds are arranged early-left, early-right, late-left, late-right.
"""
import numpy as np
import torch
from .episodes69 import signalf,meanfree as center,differ,energy
from .grid68 import layout

LAMBDA=.085
GROUPS=np.arange(32).reshape(2,2,2,4).transpose(0,2,1,3).reshape(4,8)
def dot(x,y):return x@y.transpose(-2,-1)
def inner(x,y):return (x*y).mean(-1,True)
def cos(x,y):return inner(x,y)/(energy(x)*energy(y)).clamp_min(1.e-34)
def norm(x):return x/x.square().sum(-1,True).clamp_min(1.e-36).sqrt()
def bounded(x,r=3.):return x*(r/energy(x)).clamp_max(1.)
def logratio(a,b):return (a.log()-b.log()).clamp(-12.,12.)


def basis(g,a,v):
    """Odd changes plus temporal quadrature and relative geometry (even)."""
    plan=layout("Cavity",g)[a]
    t,x,c=differ(v,plan)
    u,(dt,xx,cc)=signalf((t,x,c))
    d=norm(center(t))
    # The joint kernel will also use oriented products of t and x.
    a1=norm(center(c))
    # Always use exactly the positions of the three-frame pilot here.
    at=center(t[...,:9])
    pt=center(x[...,:9])
    odd=torch.cat((dt*.72,xx*.48,cc*.50),-1)
    info=torch.cat((logratio(energy(t),energy(x)),logratio(energy(c),energy(t)),
                    logratio(energy(center(t)),u),cos(t,x),cos(at,c),cos(pt,c),
                    (dt**4).sum(-1,True),(xx**4).sum(-1,True),
                    (a1**4).sum(-1,True),t.mean(-1,True).abs()/u),-1)
    return u,dt,d,xx,odd,info


def solve(k,noise=LAMBDA):
    diag=torch.eye(k.size(-1),device=k.device,dtype=k.dtype)
    return torch.linalg.inv_ex(k+noise*diag,check_errors=False)[0]


def kernels(a,b):
    _,_,d,x,j,s=a
    _,_,f,z,h,t=b
    # Hermitian inner product of normalized position + i velocity.
    real=.5*(dot(d,f)+dot(x,z))
    imag=.5*(dot(d,z)-dot(x,f))
    dist=((s.unsqueeze(-2)[...,:6]-t.unsqueeze(-3)[...,:6])**2).mean(-1)
    # Positive definite odd tensor and context kernels. Cross products of
    # real and imaginary blocks allow non-reciprocal secant transport.
    joint=dot(j,h)
    return joint*(.74+.16*joint.square()+.1*(-.22*dist).exp()),real,imag


def ca(a,i,j):
    return torch.cat((torch.cat((a,-i),-1),torch.cat((i,j),-1)),-2)


def group_maps(K,Q,Y):
    ids=torch.as_tensor(GROUPS,device=K.device)
    # Four disjoint fits. Use each map only on its *opposite* time and
    # side for the transfer test. No spatial independence is assumed.
    fit=K[:,ids[:,:,None],ids[:,None,:]]
    out=K[:,ids.flip(0)[:,:,None],ids[:,None,:]]
    val=Y[:,ids.flip(0)]
    truth=Y[:,ids]
    w=solve(fit)
    train=w@truth
    ref=out@train
    s=(energy(val)-energy(val-ref))/(energy(val)+energy(ref)+1.e-5)
    test=Q[:,:,ids].transpose(1,2)
    weight=test@w
    response=weight@truth
    # Positive evidence must reproduce with the spatial side and the
    # time interval both exchanged, conditional on what was measured.
    skill=s.mean(-2,True)
    local=(test.square()+.01)
    # Cross-fitted skill weighting uses similarity to the validation fold.
    near=Q[:,:,ids.flip(0)].transpose(1,2).square()+.01
    loc=(near@s)/near.sum(-1,True)
    mix=(loc*2.+skill*2.).softmax(1)
    mean=response.mean(1)
    dispersion=energy(response-mean[:,None]).mean(1)
    rho=cos(mean[:,None],response)
    quality=torch.cat((skill.mean(1).expand_as(dispersion),skill.amin(1).expand_as(dispersion),
                    loc.mean(1),loc.amin(1),rho.mean(1),rho.amin(1),
                    logratio(dispersion,energy(mean)),local.amax(-1).mean(1)[...,None]),-1)
    return mean,(mix*response).sum(1),dispersion,quality


def estimate(g,a,x,y,q):
    """x B x 32 x 75, y B x 32 x 16. q B x J x 75. Returns units,
    packet invariants, history invariants and signed spatial proposals."""
    f=basis(g,a,x)
    v=basis(g,a,q)
    u,dt,d,p,z,info=f
    scale,t=v[:2]
    ys=bounded(center(y)/u)
    k,re,im=kernels(f,f)
    l,b,c=kernels(v,f)
    w=l@solve(k)
    pred=w@ys
    phase=torch.cat((b,-c),-1)@solve(ca(re,im,re),.12)
    pr=phase[...,:32]@ys
    pi=phase[...,32:]@ys
    mean,adapt,dis,quality=group_maps(k,l,ys)
    # Increment-only and nearest signed analog controls.
    inn=dot(t,dt)
    inc=(inn@solve(dot(dt,dt),.13))@ys
    near=(inn.sign()*(inn.abs()*11.).softmax(-1))@ys
    ratio=logratio(scale,u.median(1,True).values)
    diff=(info.mean(1,True)-v[-1]).abs()
    hist=torch.cat((ratio,diff,quality,
            (l*w).sum(-1,True),l.abs().amax(-1,True),energy(w),
            (torch.cat((b,-c),-1)*phase).sum(-1,True),energy(pr),energy(pi),
            cos(pred,pr),cos(pred,inc),cos(pred,mean),cos(mean,adapt),
            energy(ys).mean(1,True).expand_as(scale),energy(pred)/(energy(pred)+dis+1.e-6)),-1)
    moves=torch.stack([bounded(z,2.5) for z in (pred,pr,pi,mean,adapt,inc,near)],-2)
    assert hist.size(-1)==31 and v[-1].size(-1)==10
    return scale,v[-1],hist,moves
