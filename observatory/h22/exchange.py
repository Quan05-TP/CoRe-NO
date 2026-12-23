"""Fit crossed conditional propagation from one exterior per deployment.

When sampling training blocks index 2*i+j has source i and medium j.
The swaps use two different observations and neither contains any
reading from the cell whose label is predicted. No swap at deployment.
"""
import math
import numpy as np
import torch
from torch import nn
from ..h15 import coherence,orbit,operator
from ..h15.source import rms
from ..h17 import propagation as P,ascent
from ..h20 import carrier
from . import bank as B

def other(x,coordinate):
    if coordinate not in (1,2,3):raise ValueError(coordinate)
    return x.reshape(-1,4,*x.shape[1:])[:,[i^coordinate for i in range(4)]].reshape_as(x)

def source(x):
    return x.reshape(-1,2,*x.shape[1:]).flip(1).reshape_as(x)

def medium(x):
    return x.reshape(-1,2,2,*x.shape[1:]).flip(1).reshape_as(x)

def split_complex(a,z):
    u,v=a.unbind(-1)
    c,s=z.unbind(-1)
    return torch.stack((c*u-s*v,s*u+c*v),-1)

def mix(a,rot):
    x,y=a.unbind(-2)
    c,s=rot.unbind(-1)
    return torch.stack((c*x-s*y,s*x+c*y),-2)

class Propagator(nn.Module):
    """Common generator, conditioned by coefficients on a union of clocks.

    Modes are paired in a transverse DCT. A conditional 2x2 unitary
    scattering map lifts a source into the two incoming scales. Each
    then travels under the analytic attenuated sine and cosine table.
    """
    def __init__(self,h,k,variant):
        super().__init__()
        self.variant=variant
        self.k=k
        tail={"NoDepth":"flat","NoScale":"noscale","Static":"static"}.get(variant,"coherent")
        self.path=carrier.Dictionary(h,k,tail)
        del self.path.form
        self.exc=nn.Linear(h,8*k)
        self.law=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h//2),nn.SiLU(),nn.Linear(h//2,10*k))
        self.exc.weight.data.mul_(.21)
        self.exc.bias.data.zero_()
        self.law[-1].bias.data.zero_()
        self.law[-1].weight.data.mul_(1.4)
        self.register_buffer("depth",torch.arange(1,11).float())
        self.register_buffer("time",torch.tensor([-3.5,-1.5,-.5,.5,1.5]))
        self.action=None

    def scatter(self,a,q):
        # [batch, orientations, 2 scales, k modes, 2 directions, 2 quadratures].
        s=a.shape[:2]
        a=a.reshape(*s,2,self.k,2,2)
        h=q.reshape(*s,5,self.k,2)
        angle,lp,rp,lg,rg=h.unbind(-3)
        if self.variant=="NoScale"or self.action=="nospin":angle=0.*angle
        if self.variant=="NoPhase"or self.action=="nophase":lp,rp=0.*lp,0.*rp
        if self.variant=="NoLaw"or self.action=="nolaw":
            angle,lp,rp,lg,rg=[t*0. for t in (angle,lp,rp,lg,rg)]
        phase=1.85*torch.tanh(torch.stack((lp,rp),-3))
        gain=1.+.88*torch.tanh(torch.stack((lg,rg),-3))
        coupled=mix(a.transpose(-4,-2),torch.stack((angle.cos(),angle.sin()),-1).transpose(-3,-2).unsqueeze(-2))
        coupled=coupled.transpose(-4,-2)
        phase=torch.stack((phase.cos(),phase.sin()),-1)
        return (gain.unsqueeze(-1)*split_complex(coupled,phase)).flatten(-4)

    def table(self):
        # [2 transverse groups,k,2 propagation directions,2 quadratures,500]
        return self.path.table(self.time,self.depth)

    def forward(self,h,n=0):
        a=self.exc(h)
        q=self.law(h)
        if n:
            e=source(a[-n:])
            v=medium(q[-n:])
            if self.variant=="Reversed":e,v=medium(a[-n:]),source(q[-n:])
            if self.variant=="Sham":e,v=e.roll(4,0),v.roll(4,0)
            if self.variant=="NoSwap":e,v=a[-n:],q[-n:]
            a,q=torch.cat((a,e)),torch.cat((q,v))
        return self.scatter(a,q)@self.table()

class Exchange(ascent.Flow):
    def __init__(self,mode,fit,variant="Full",h=128,k=24,depth=3):
        plan=B.geometry(mode)[0]
        super().__init__(plan,fit,8 if mode=="Twelve"else 4,"Joint",h,k)
        self.variant=variant
        self.layers=self.layers[:depth]
        self.map=Propagator(h,k,variant)

    def fields(self,z,n=0):
        h,gain=self.encode(z)
        if n:
            ref=source(gain[-n:])
            if self.variant=="Reversed":ref=medium(gain[-n:])
            if self.variant=="Sham":ref=ref.roll(4,0)
            if self.variant=="NoSwap":ref=gain[-n:]
            gain=torch.cat((gain,ref))
        v=self.map(h,n)
        w=v.gather(2,self.order.expand(len(v),-1,-1))*self.sign[None,:,None]
        return w.mean(1)*gain[:,0]

    def forward(self,z):return self.fields(z)[:,self.central]

def physical(d,scales):
    return d*scales.reshape(-1,1)

def risk(m,z,y,n,weight=.36):
    # Last column is the exterior scale divided by a common scale within each block.
    f=m.fields(z,n)
    a=f[:len(z)]
    t=y[:,:16]
    obj=operator.objective
    base=obj(a[:,m.central],t)
    def compare(p,u):
        p=p.view(-1,5,100)
        u=u.reshape_as(p)
        return obj(p,u)+.25*obj(p[:,2:]-p[:,1:-1],u[:,2:]-u[:,1:-1])
    if not n:return base
    target=y[-n:,16:516]
    s=y[-n:,-1:]
    ref=source(s)
    if m.variant=="Reversed":ref=medium(s)
    if m.variant=="Sham":ref=ref.roll(4,0)
    if m.variant=="NoSwap":ref=s
    p=physical(f[-n:],ref)
    u=physical(target,s)
    transfer=obj(p[:,m.central],physical(t[-n:],s))+.30*compare(p,u)
    return base+.29*compare(a[-n:],target)+weight*transfer
