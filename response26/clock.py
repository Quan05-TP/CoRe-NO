"""Measure evidence for a finite prediction horizon from divided differences.

The power statistic is homogeneous of order six in the reporting interval
on a smooth nonstationary field. It is computed on a common set of sites,
so missing instruments do not masquerade as temporal variation.
"""
import torch
import numpy as np
from . import extension as E
J,L,T,O,I,M = E.J,E.L,E.T,E.O,E.I,E.M


def stencil(mode):
    triple,lag,*_ = J.locations(mode)
    sites=I.sites()[I.arrays()[mode]]
    lookup={tuple(g):k for k,g in enumerate(sites)}
    h=3 if lag==2 else 8
    return np.vstack((triple,[lookup[i,j,-h]for i,j,t in sites[triple[0]]])).astype(np.int64)


def statistic(x,net):
    i=net.stencil
    a,b,c,d=x.index_select(1,i.flatten()).reshape(len(x),4,16).unbind(1)
    h,v=(3,2) if net.lag==2 else (8,7)
    # First differences and *second divided differences* for the same 16 sites.
    q,p,r=a-b,(b-c)/(net.lag-1.),(c-d)/(h-net.lag)
    u,w=(q-p)/net.lag,(p-r)/v
    def norm(t):
        return t.square().mean(-1,keepdim=True).sqrt()
    amp=((norm(q)+norm(p)+norm(r))/3.).clamp_min(1.e-12)
    # Use an exact zero numerator on a constant trace. Only divide by
    # a strictly positive scale. In particular there is no fake jerk.
    var=norm(a-a.mean(1,keepdim=True))+.001
    alpha=(norm(u)+norm(w))/amp
    jerk=(6./h)*norm(u-w)/amp
    beta=amp/var
    joint=(alpha*beta).square()*jerk
    return joint,alpha,jerk,beta


def bridge(x,net):
    joint,a,j,b=statistic(x,net)
    d=.59 if net.lag==2 else .405
    if net.name=="Relax":
        d*=.85
    if net.name=="Hard":
        d*=1.1
    if net.name=="Low":
        d*=.67
    if net.name=="Upper":
        d*=1.23
    if net.name=="Curved":
        joint=a.square()*j*b*.35
    if net.name=="Second":
        joint=(a*b).pow(3)
        d=.56 if net.lag==2 else .38
    odds=(joint/d**6).clamp_max(10.)
    if net.name=="Odds":
        return odds/(odds+1.)
    if net.name=="Max":
        return odds.clamp_max(1.)
    if net.name=="Constant":
        return b*0.
    # Smoothstep in the normalized power. Exact unit response
    # above the crossover, with zero slope at both endpoints.
    p=odds.clamp_max(1.)
    return p.square()*(3.-2.*p)


class Net(E.Net):
    def __init__(self,kind,mode,w,parts,data):
        super().__init__(kind,mode,w,parts,data)
        self.register_buffer("stencil",torch.as_tensor(stencil(mode)))
        if kind not in ("Local","Lead","NoRate","NoShape"):
            self.synchronous=L.Present(mode,"PairRate",data)

    def weight(self,x):
        return bridge(x,self)


def build(mode,kind,data):
    name=kind.split(".")[-1]
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Net(name,mode,w,d,data),E.loss
