"""Predict a decomposition of the response, never a decomposition of hidden inputs.

An exterior cannot, in general, determine either the source or the
medium individually. Learn their projected effects on the signed
observable of interest. A group has two source rows and two medium
columns. The source, medium and interaction targets, and their
complement sum to the true response for each and every cell.
"""
import torch
from torch import nn
import numpy as np
from . import bank as B
from ..h15 import operator
from ..h15.source import rms
from ..h17 import ascent,propagation as P

def components(v,unbiased=True):
    a=v.reshape(-1,2,2,v.shape[-1])
    # Q_source and Q_medium average over the indicated index.
    # With independent donors, the leave-one-out version conditions on
    # the target index and excludes that index from nuisance averages.
    if unbiased:
        other=a.flip((1,2))
        s=a.flip((2,))-other
        m=a.flip((1,))-other
        r=a-s-m-other
        return torch.stack((other,s,m,r),-2).reshape(len(v),4,-1)
    other=a.mean((1,2),keepdim=True)
    s=a.mean(2,keepdim=True)-other
    m=a.mean(1,keepdim=True)-other
    r=a-other-s-m
    return torch.stack((other.expand_as(a),s.expand_as(a),m.expand_as(a),r),-2).reshape(len(v),4,-1)

def walsh(v):
    # Factorial coordinates, orthonormal for the four cells.
    a,b,c,d=v.reshape(-1,4,v.shape[-1]).unbind(1)
    return .5*torch.stack((a+b+c+d,a-b+c-d,a+b-c-d,a-b-c+d),1)

def effect_label(y,unbiased=True):
    # Ratios denormalize each corner back to one common physical unit.
    # Loss is evaluated in that unit. Do not rescale donors using the
    # target's potentially small scale.
    y0=y[:,:16]
    v=y0*y[:,-1:]
    return components(v,unbiased)

OPTIONS=("Plain","ANOVA","Center","Decompose","Equal","Interaction","Strict","Matched","Permuted","Low","Fast")

class Project(ascent.Flow):
    def __init__(self,mode,fit,variant="ANOVA",h=112,k=24,depth=3):
        if variant not in OPTIONS:raise ValueError(variant)
        plan=B.geometry(mode)[0]
        super().__init__(plan,fit,8 if mode=="Twelve"else 4,"Free",h,k)
        self.variant=variant
        self.layers=self.layers[:depth]
        self.head=nn.Linear(h,64)
        self.head.bias.data.zero_()
        self.head.weight.data.mul_(.085)
        self.action=None
    def estimates(self,h,gain):
        raw=self.head(h).view(len(h),self.g,4,16)
        pieces=raw.gather(-1,self.output[None,:,None].expand_as(raw))
        return (pieces*self.sign[None,:,None,None]).mean(1)*gain[:,0,None]
    def read(self,z,n=0):
        h,gain=self.encode(z)
        q=self.estimates(h,gain)
        v=q.sum(1)
        f=None
        if n or self.variant=="Plain":
            f=self.map.coefficients(h)
            if self.variant=="Plain":v=(f[:,:,self.central].gather(2,self.output[None].expand(len(h),-1,-1))
                *self.sign[None,:,None]).mean(1)*gain[:,0]
            if n:
                f=(f[-n:].gather(2,self.order[None].expand(n,-1,-1))*self.sign[None,:,None]).mean(1)*gain[-n:,0]
        if self.action=="nojoint":v=v-q[:,3]
        if self.action=="source":v=q[:,0]+q[:,1]
        if self.action=="medium":v=q[:,0]+q[:,2]
        return v,q,f
    def forward(self,z):return self.read(z)[0]

def objective(m,z,y,n,weight=.36):
    p,q,f=m.read(z,n)
    target=y[:,:16]
    obj=operator.objective
    loss=obj(p,target)
    if not n:return loss
    t=y[-n:,16:516].reshape(n,5,100)
    a=f.view_as(t)
    loss=loss+.29*obj(a,t)+.0725*obj(a[:,2:]-a[:,1:-1],t[:,2:]-t[:,1:-1])
    if m.variant=="Plain":return loss
    if m.variant=="Fast":return loss+.10*obj(f[:,m.central],target[-n:])
    s=y[-n:,-1:]
    target=target[-n:]
    p=p[-n:]
    q=q[-n:]
    if m.variant=="Permuted":
        # Swap unrelated members across groups with the same row distribution.
        # The sum still equals the paired target, yet labels are unrelated.
        labels=components((target*s).reshape(4,-1,16).transpose(0,1).reshape(n,16),False)
        labels=labels.view(-1,4,4,16).transpose(0,1).reshape(n,4,16)
    else:labels=effect_label(y[-n:],m.variant in ("ANOVA","Strict","Low"))
    part=(rms(q*s[:,None]-labels)/(.25+rms(target*s)[:,None])).mean()
    if m.variant=="Equal":part=obj(q*s[:,None],labels)
    if m.variant=="Matched":part=obj(q.sum(1)*s,target*s)
    if m.variant=="Low":weight=.12
    if m.variant=="Interaction":
        # Compare the field's signed changes when either or both causes move.
        co=walsh(target*s)
        part=obj(walsh(p*s)[:,1:],co[:,1:])
    if m.variant in ("Decompose","Strict"):
        co=walsh(target*s)
        part=.5*(part+obj(walsh(p*s)[:,1:],co[:,1:]))
    return loss+weight*part
