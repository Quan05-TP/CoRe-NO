"""Phasors anchored to measured contrasts, with a learnable transfer law."""
import math
import numpy as np
import torch
from torch import nn
from ..h15 import reader,operator
from ..h17 import propagation
from ..h18 import blend
from . import geometry


def waves(k):
    # Each direction is accompanied by a pair of other spatial scales.
    if k%3:raise ValueError(k)
    ix=np.arange(k//3)
    a=(.09+.39*((ix+.15)*.61803398875%1.))*np.pi
    w=(.062+.67*((ix+.53)*.7548776662%1.))*np.pi
    slow=ix%2==0
    w[slow]*=.112
    # A triplet has the same phase velocity and direction, with the
    # second and third member bracketing the carrier in wavenumber.
    mult=np.array([.55,1.,1.62])
    theta=(ix*.41421356237%1.)*np.pi
    omega=np.minimum(w[:,None]*mult,2.98)
    kt=(np.cos(theta)*a)[:,None]*mult
    kn=(np.sin(theta)*a)[:,None]*mult
    return np.stack((kt,kn,-omega),2).reshape(-1,3)


def transforms(g):
    matrices=[np.diag([a,b])for a,b in ((1,1),(-1,1),(1,-1),(-1,-1))]
    if g==8:matrices+=[m[::-1]for m in matrices[:4]]
    if len(matrices)!=g:raise ValueError(g)
    return np.stack(matrices)


def harmonic(pos,q):
    a=pos@q.T
    return np.stack((np.cos(a),np.sin(a)),-1)


def adjacent(plan):
    delta=plan[:,None]-plan[None,:]
    before=(delta[:,:,2]>0)&(np.abs(delta[:,:,:2]).sum(-1)==0)
    dist=np.where(before,delta[:,:,2],np.inf)
    i=np.flatnonzero(before.any(1))
    j=dist.argmin(1)[i]
    return i,j


def basis(plan,g,k,rule="linear"):
    # Observed impulses are time differences at the very same station.
    # Fit their quadrature by a weighted ridge inverse, using no labels.
    q=waves(k)
    i,j=adjacent(plan)
    xy=np.einsum("gij,bj->gbi",transforms(g),plan[:,:2]-9.5)
    t=np.broadcast_to(plan[None,:,2:],xy.shape[:2]+(1,))
    p=np.concatenate((xy,t),-1)
    obs=harmonic(p,q)
    diff=obs[:,i]-obs[:,j]
    dt=t[:,i,0]-t[:,j,0]
    weight=np.exp(-.04*(xy[:,i,1]+4.5)**2+.043*t[:,i,0])/(1.+.33*dt)**2
    gram=np.einsum("gnkj,gnki,gn->gkji",diff,diff,weight)
    ridge=.012+np.trace(gram,axis1=-2,axis2=-1)*.036
    a=np.linalg.inv(gram+ridge[:,:,None,None]*np.eye(2))
    coeff=np.einsum("gkji,gnki,gn->gkjn",a,diff,weight)
    D=np.eye(len(plan))[i]-np.eye(len(plan))[j]
    inv=coeff@D
    # Full intervals. Only these target factors contain forecast times.
    r=propagation.locations().numpy().astype(np.float64)
    coords=np.stack([r[:,1]-5,r[:,2]-5.5,r[:,0]],1)
    if rule=="flat":coords[:,1]=-5.5
    elif rule=="reverse":coords[:,1]=-11-coords[:,1]
    elif rule=="static":coords[:,2]=-.5
    elif rule!="linear":raise ValueError(rule)
    shift=np.array([0.,0.,.5])
    field=harmonic(coords+shift,q)-harmonic(coords-shift,q)
    return torch.tensor(inv,dtype=torch.float32),torch.tensor(field.transpose(1,2,0),dtype=torch.float32)


class Signal(nn.Module):
    def __init__(self,plan,g,h,k,kind):
        super().__init__()
        self.k,self.kind=k,kind
        rule={"Flat":"flat","Reverse":"reverse","Static":"static"}.get(kind,"linear")
        A,F=basis(plan,g,k,rule)
        operator.register(self,dict(A=A.flatten(0,2).T,F=F.flatten(0,1)))
        self.gain=nn.Linear(h,k*4)
        self.gain.weight.data.mul_(.5)
        self.gain.bias.data.zero_()
        self.extra=nn.Linear(h,k*2)
        self.extra.weight.data.mul_(.18)
        self.extra.bias.data.zero_()

    def coefficients(self,h,z,s,sign,action=None):
        b,g=h.shape[:2]
        # A is shared over time, learned gates choose the transmitted modes.
        measured=(z@self.A).view(b,g,self.k,2)*sign[None,:,None,None]
        observed=measured/(.035+s[:,:,:,None])
        anchor=observed*torch.rsqrt(1.+.10*observed.square().sum(3,keepdim=True))
        quadrature=torch.stack([-anchor[...,1],anchor[...,0]],3)
        factors=self.gain(h).view(b,g,self.k,4)
        a,b1,c,d=factors.unbind(3)
        supplied=self.extra(h).view_as(anchor)
        if self.kind=="Free":return supplied.flatten(2)
        # Positive real transfer, controlled phase rotation, and transfer
        # between members of a triplet with equal phase velocity.
        local=anchor*(a+.045).sigmoid().unsqueeze(3)
        turn=quadrature*b1.tanh().unsqueeze(3)
        grouped=anchor.view(*anchor.shape[:2],self.k//3,3,2)
        mix=c.tanh().unsqueeze(3)*grouped.roll(1,3).flatten(2,3)
        mix=mix+d.tanh().unsqueeze(3)*grouped.roll(-1,3).flatten(2,3)
        if self.kind=="Positive":return (.40*local).flatten(2)
        if self.kind=="Real":turn=0.*turn
        if self.kind=="Same":mix=0.*mix
        if self.kind=="Strict":supplied=0.*supplied
        if action=="no_transfer":mix=0.*mix
        if action=="prior":local,turn,mix=0.*local,0.*turn,0.*mix
        if action=="no_turn":turn=turn*0.
        return (supplied+.18*(local+turn+.66*mix)).flatten(2)


class Cone(blend.Dual):
    def __init__(self,name,kind,data,h=192,k=96):
        super().__init__(name,data,"Free",h)
        self.map=Signal(reader.geometry(name),self.g,h,k,kind)
        self.action=None
    def encode(self,z):
        h,s=super().encode(z)
        return (z,h),s
    def decode(self,state,scale,count=0):
        z,h=state
        f=self.map.F
        c=self.map.coefficients(h,z,scale,self.sign,self.action)
        y=c@f[:,self.central]
        signed=scale*self.sign[None,:,None]
        parts=y.gather(2,self.output.expand(len(c),-1,-1))*signed
        aux=None
        if count:
            field=c[-count:]@f
            aux=(field.gather(2,self.order.expand(count,-1,-1))*signed[-count:]).mean(1)
        return parts.mean(1),parts,aux


def build(name,arm,data):
    core,kind=arm.split(".")
    if core=="Cone":return Cone(name,kind,data)
    if core=="Inward":
        from .inward import Inward
        return Inward(name,kind,data)
    raise ValueError(arm)
