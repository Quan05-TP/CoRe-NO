"""Infer an interior evolution and train it to commute with advancing time.

Predicting independently at each location and time cannot enforce that
a change in observation time moves a fitted hidden wave along its orbit.
Use a common, conditional unitary time update over an inferred pair of
modes. Learn spatial readout at every depth with alternatives that force
the advance to interact with directed penetration. All trainable models
see one exterior history at a time. Neighbor links enter only the loss.
"""
import torch
import numpy as np
import math
from torch import nn
from ..h15 import reader,coherence,orbit,operator as op,laws
from ..h15.source import rms
from ..h17 import propagation as P,ascent
from . import losses

def multiply(a,b):
    x,y=a.unbind(-1)
    u,v=b.unbind(-1)
    return torch.stack((x*u-y*v,y*u+x*v),-1)

def unit(angle):return torch.stack([angle.cos(),angle.sin()],-1)

def rotate(a,angle):
    p,q=a.unbind(-2)
    c,s=angle.cos()[...,None],angle.sin()[...,None]
    return torch.stack((c*p-s*q,s*p+c*q),-2)

def shift(a,angle,delta):
    # R diag(exp(i*d*delta_j)) R^T
    return rotate(multiply(rotate(a,-angle),unit(delta)),angle)

def frequencies(k):
    i=torch.arange(k)
    base=.092+.788*((i+.36)*.754877666%1.)
    fast=base*1.84
    slow=base*.24
    return torch.stack([slow,fast],1)

def dct(n):
    u=torch.arange(n)
    a=(math.pi*(u[:,None]+.5)*u[None]/n).cos()*math.sqrt(2./n)
    a[:,0]/=math.sqrt(2.)
    return a

def initialize(k):
    # First component biased toward coarse transverse structures.
    i=torch.arange(k)
    coarse=(i%4)
    fine=torch.tensor([1,2,3,2,5,4,8,9])[i%8]
    v=dct(10).T[torch.stack([coarse,fine],1)]
    power=(.24+.65*((i+.17)*.414213562%1.))*torch.where((i%2)==0,1.,-1.)
    return v,torch.stack((power*.42,power*1.4),1)*math.pi


class Channel(nn.Module):
    """Conditioned temporal shift followed by learned spatial transport."""
    def __init__(self,h,k,kind):
        super().__init__()
        self.k,self.kind=k,kind
        v,r=initialize(k)
        self.head=nn.Linear(h,7*k)
        self.head.weight.data.mul_(.16)
        self.head.bias.data.zero_()
        self.space=nn.Parameter(v.clone())
        self.shape=nn.Parameter(torch.randn(k,2,10,10,2)*.18)
        self.drift=nn.Parameter(torch.zeros(k,2))
        self.angle=nn.Parameter(torch.full((k,),.31))
        self.shift=nn.Parameter(torch.zeros(k,2))
        self.decay=nn.Parameter(torch.full((k,2),-1.5))
        op.register(self,dict(base=frequencies(k),freq=r,dist=torch.arange(10)+1.,
                  shuffle=torch.tensor([5.,10.,2.,9.,1.,7.,3.,8.,6.,4.]),
                  grid=torch.tensor([-3.,-1.,0.,1.,2.])))
    def geometry(self):
        # Projection onto transverse profiles of two interfering branches.
        # The dictionary columns carry the spatial phase of each incident
        # mode in the coordinates *before* a time step. No branch resets.
        q=self.freq+.77*self.drift.tanh()
        rot=self.angle
        if self.kind=="Separate":rot=rot*0.
        d=self.dist
        if self.kind=="Shallow":d=torch.ones_like(d)
        if self.kind=="Scramble":d=self.shuffle
        ph=unit(q[...,None]*d)
        mag=torch.exp(-torch.nn.functional.softplus(self.decay)[...,None]*d*.16)
        weights=self.space
        c,s=rot.cos()[:,None],rot.sin()[:,None]
        u,w=weights.unbind(1)
        forward=torch.stack([u*c+w*s,w*c-u*s],1)
        value=forward[:,:,:,None,None]*(ph*mag[...,None])[:,:,None]
        x,y=value.unbind(1)
        c,s=(t[...,None,None]for t in (c,s))
        f=torch.stack([x*c-y*s,y*c+x*s],1)
        if self.kind.startswith("Implicit"):return self.shape
        return f


    def dictionary(self):
        t=self.geometry()
        # The field is Re(transmitted phase times temporal amplitude).
        return torch.stack([t[...,0],-t[...,1]],2).flatten(0,2).flatten(1)/math.sqrt(self.k)

    def state(self,x):
        raw=self.head(x).view(len(x),x.size(1),self.k,7)
        # Sign-changing shifts are permitted. Learn an oriented time frame.
        a=raw[...,:4].view(*raw.shape[:-1],2,2)
        theta=.78*raw[...,4].tanh()
        if self.kind in ("Separate","NoTimeMix"):theta=0.*theta
        rate=self.base+.5*self.shift.tanh()+.91*raw[...,5:].tanh()
        if self.kind=="Constant":rate=self.base+.5*self.shift.tanh()+0.*raw[...,5:]
        if self.kind=="Static":rate=0.*rate
        return a,theta,rate

    def transport(self,state,times):
        a,theta,rate=state
        t=times[None,None,:,None,None]
        return shift(a[:,:,None],theta[:,:,None],rate[:,:,None]*t).flatten(3)

    def forward(self,x,amount):
        a=self.state(x)
        m=self.dictionary()
        n,g=x.shape[:2]
        u=shift(a[0],a[1],2.*a[2]).flatten(2)
        z=u@m
        if not amount:return z,None
        sub=tuple(k[-amount:]for k in a)
        v=self.transport(sub,self.grid[:-1])@m
        return z,torch.cat([v,z[-amount:,:,None]],2).flatten(2)


class Advance(ascent.Flow):
    def __init__(self,plan,data,g,kind,h=192,k=48):
        super().__init__(plan,data,g,"Free",h=h)
        self.kind=kind
        if kind.startswith("Direct"):
            self.advance=None
        else:
            self.map=None
            self.advance=Channel(h,k,kind)
    def decode(self,state,gain,count=0):
        if self.advance is None:
            return super().decode(state,gain,count)
        z,a=self.advance(state,count)
        signed=gain*self.sign[None,:,None]
        parts=z[:,:,self.central-400].gather(2,self.output.expand(len(z),-1,-1))*signed
        field=None
        if count:
            field=(a.gather(2,self.order.expand(count,-1,-1))*signed[-count:]).mean(1)
        return parts.mean(1),parts,field

    def objective(self,z,y):
        return op.objective(self.forward(z),y)

def build(name,kind,data):
    return Advance(reader.geometry(name),data["fit"],reader.group(name),kind)
