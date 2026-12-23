"""Separate identifiable direction, conditional coherence and response size.

The first derivative of geometric reconstruction risk at zero measures
alignment with the unit response direction. Its norm need not track
unobserved kinetic energy. Fit that derivative directly at each depth,
then learn a positive scale from the trace under actual reconstruction
risk. The gradient of the scale loss cannot redefine the direction labels.
"""
import torch
from torch import nn
from ..h15 import operator
from ..h15.source import rms
from ..h17 import propagation as P
from . import arrival


def metric(x):
    return (.0004+x.square().mean(-1,keepdim=True)).sqrt()


def direction(v):
    return v/metric(v)


def score(v,y):
    # The population minimizer is E[Y / rms_epsilon(Y) | X].
    return (v-direction(y)).square().mean()


def extent():
    # Group the center into one response, and annuli strictly outside it.
    xy=torch.arange(10)
    d=torch.minimum(xy,9-xy)
    radius=torch.minimum(d[:,None],d[None,:]).flatten()
    part=radius.clamp(max=3)
    one=nn.functional.one_hot(part,4).float()
    return one/one.sum(0),part


def shell_loss(v,y,Q):
    norm=(.0004+y.square()@Q).sqrt()
    h=(y/(norm@((Q>0).to(v.dtype)).T))
    return ((v-h).square()@Q).mean()


class Meridian(arrival.Arrival):
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,kind,data,h,k)
        self.constant_rate=kind!="Joint"
        self.ruler=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,64),nn.SiLU(),nn.Linear(64,40))
        self.ruler[-1].weight.data.mul_(.08)
        self.ruler[-1].bias.data.zero_()
        self.ruler[-1].bias.data[:20]=-1.
        q,g=extent()
        operator.register(self,dict(energy=q,zone=g))

    def estimate(self,h,gain,count=0):
        y,p,f=super().decode(h,torch.ones_like(gain),count)
        a,c=self.ruler(h.mean(1)).reshape(len(h),2,5,4).unbind(1)
        # Positive conversion from directional response into amplitude.
        # The second channel can damp directions of low coherence.
        e=nn.functional.softplus(a)+.001
        weight=.23+.99*c.sigmoid()
        scale=gain*e
        if self.rule=="Static"or self.action=="static":
            scale=gain*(.31+e*0.)
        if self.rule=="Magnitude"or self.action=="magnitude":
            weight=weight*0.+1.
        scale=scale*weight
        sc=scale[:,-1,-1,None]
        field=None
        if count:
            d=scale[-count:].index_select(-1,self.zone).flatten(1)
            field=f*d
        return (y*sc,p*sc.unsqueeze(1),field),y,f,e

    def decode(self,state,scale,count=0):
        return self.estimate(state,scale,count)[0]

    def learning(self,z,y,count):
        # The per-annulus denominator depends on truth at training only.
        h,g=self.encode(z)
        (p,parts,field),v,u,e=self.estimate(h,g,len(z))
        target=y[-count:,16:516].reshape(count,5,100)
        raw=u[-count:].reshape(count,5,100)
        shape=score(v,y[:,:16])+.44*shell_loss(raw,target,self.energy)
        level=rms(y[:,:16])
        loggain=(e[:,-1,-1,None]*g[:,0]+.01).log()
        amplitude=(loggain-(level+.01).log()).abs().mean()
        if self.rule in ("NoAngle","Free"):shape=0.*shape
        if self.rule in ("NoEnergy","Free"):amplitude=0.*amplitude
        return field,.126*shape+.05*amplitude
