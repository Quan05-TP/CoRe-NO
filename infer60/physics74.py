"""Estimate signed repeatability across aligned and misaligned contrasts.

A per-hole estimate, with no test-set pooling. Additional evidence for
a repeatable direction is obtained from simultaneous external stations,
not from a fitted label in the missing square.
"""
import torch
from . import layout74 as l,adapt74 as f
from reach53.frames import dct

EPS=1.e-45


def ctr(x):return x-x.mean(-1,True)


def rms(x):return x.square().mean(-1).sqrt()


def lines(v,j):
    assert j in (1,2)
    x=v[...,27:].double().unflatten(-1,(4,3,2,2))
    return x[...,1]-x[...,0]


def scatter(v,j):
    # Average on opposing rays before forming the three line contrasts.
    u=lines(v,j)
    a=ctr(u[...,0].mean(-1))
    b=ctr(u[...,1].mean(-1))
    s=(a+b)*.5
    h=(a*b).mean(-1)
    t=s.square().mean(-1)
    p=(a-b).square().mean(-1)/4.
    return s,h,t,p


def shape(x,j):
    y=x[...,None]if j==1 else x[...,None,:]
    return y.expand(*x.shape[:-1],4,4).flatten(-2)


def coherence(h):
    # h contains the first 20 external histories with the complete
    # potential layouts, grouped by location and then time.
    a=[]
    for j in (1,2):
        _,v,t,p=scatter(h[:,:,j],j)
        score=v.sum(-1)/t.sum(-1).clamp_min(EPS)
        floor=(v.unflatten(-1,(4,5)).sum(-1)>0.).double().mean(-1)
        corr=v.sum(-1)/v.square().sum(-1).clamp_min(EPS).sqrt()
        a.append(torch.stack((score,floor,corr),-1))
    return torch.stack(a,1)


def spectrum(x):
    return torch.as_tensor(dct(),device=x.device,dtype=torch.double)


def project(v,j):
    if not j:return torch.zeros_like(v)
    x=v.unflatten(-1,(4,4))
    return shape(x.mean(-1 if j==1 else -2),j)


def basis(v,g,a,model):
    net=f.h53(model,v,g,a)
    reg=f.akr(v,g,a)
    zero=torch.zeros_like(reg)
    dc=net.mean(-1,True)
    if a:
        p,h,t,b=scatter(v,a)
        local=shape(p,a)
        plugin=local*(h/t.clamp_min(EPS)).clamp(0.,1.)[...,None]
    else:local=plugin=zero
    return torch.stack((ctr(net),ctr(reg),zero,local,plugin),-2),dc


def choices(h,g,model):
    x,y=l.gather(h,g)
    z=ctr(y)
    rank=coherence(x)
    out=[]
    for j in range(3):
        bank,dc=basis(x[:,:,j],g,j,model)
        k=bank[...,3,:]
        opt=(k*z).sum((1,2))/k.square().sum((1,2)).clamp_min(EPS)
        step=opt.clamp(0,1)
        theta=rank[:,j-1,0].clamp(0,1)if j else step
        joint=.5*(theta+step)
        direct=k*joint[:,None,None]
        raw=bank[...,0,:]
        control=raw-project(raw,j)+direct
        loss=rms(z[:, :,None]-bank).mean(1)
        guess=rms(z-direct).mean(1)
        gap=rms(z-control).mean(1)
        out.append(torch.cat([loss,guess[:,None],gap[:,None],
              torch.stack((step,theta,joint),-1)],-1))
    return rank,torch.stack(out,1)


def proposals(summary,j,v,g,model):
    bank,dc=basis(v,g,j,model)
    net,kr,zero,raw,single=bank.unbind(-2)
    step,ratio,both=summary[:,j,-3:].unbind(-1)
    vals=[raw*item[:,None,None]for item in (step,ratio,both)]
    curr=net-project(net,j)+vals[2] if j else net
    stack=torch.stack((net,kr,zero,raw*.25,raw*.5,raw,single,*vals,curr),-2)
    return stack,dc


MODES=("H53","AKR","Zero","Quarter","Half","Full","OnePair","Regression","Aligned","Shared","Replace")
