"""Predict direction-dependent spatial weights from measured scale transport.

We fit a partition of unity on each receiver. Reflections may correspond
to the two *different* sides of a forced fluid. Their direct observations
can favor different depth profiles, while the sum of their weights is
constant on every receiver and time slice.
"""
import torch
from torch import nn
from ..h15 import reader,operator
from ..h15.source import rms
from ..h17 import propagation as P
from . import section,arrival


def location():
    p=P.locations()
    u=(p[:,1]-5.)/4.5
    v=(p[:,2]-5.5)/4.5
    q=p[:,0]/3.5
    return torch.stack([u*0.+1.,u,v,u*v,u.square(),q,v*q,u*q])


def share(logit,basis,order):
    # One support may be absent in the current instrument arrangement.
    # Predict a score in local coordinates, then compare in the original frame.
    n,g,_=logit.shape
    a=logit@basis
    return g*a.gather(2,order[None].expand(n,-1,-1)).softmax(1)


class Partition(arrival.Arrival):
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,kind,data,h,k)
        self.constant_rate=kind!="Joint"
        matrix,support=section.measures(reader.geometry(name),self.g)
        basis=location()
        operator.register(self,dict(section=matrix,supported=support,profiles=basis))
        # The signs on the near and far orientations are available to
        # the geometry-aware arm. Absolute position is common to all models.
        self.weights=nn.Sequential(nn.Linear(28,64),nn.SiLU(),nn.Linear(64,8))
        self.context=nn.Linear(h,8)
        self.weights[-1].weight.data.mul_(.28)
        self.weights[-1].bias.data.zero_()
        self.context.weight.data.mul_(.22)
        self.context.bias.data.zero_()

    def encode(self,z):
        h,gain=super().encode(z)
        f=section.observed(z,self.section,self.g)
        x=(z@self.section).view(len(z),self.g,4,5)
        first=x[:,:,0,:]
        signed=first*self.sign[None,:,None]
        v=signed/(.03+rms(signed))
        geo=torch.cat([v[:,:,:2],self.sign[None,:,None].expand(len(z),-1,-1),
                      self.supported[None,:,None].expand(len(z),-1,-1)],-1)
        if self.rule=="Sym"or self.action=="sym":geo=geo*0.
        inputs=torch.cat([f,geo],-1)
        logits=self.weights(inputs)
        content=self.context(h)
        if self.rule=="NoRead"or self.action=="noread":logits=0.*logits
        if self.rule=="Read"or self.action=="read":content=0.*content
        score=.76*(logits+content).tanh()
        if self.rule=="Tied"or self.action=="tied":
            score=torch.cat([score[:,:,:1],0.*score[:,:,1:]],-1)
        if self.rule=="Uniform"or self.action=="uniform":score=0.*score
        if self.action=="swap":score=-score
        return (h,score),gain


    def decode(self,state,scale,count=0):
        h,score=state
        signed=scale*self.sign[None,:,None]
        weights=share(score,self.profiles,self.order)
        if count:
            field=self.field_at(h)
            c=field[:,:,self.central]
            f=field[-count:].gather(2,self.order.expand(count,-1,-1))
            aux=(f*signed[-count:]*weights[-count:]).mean(1)
        else:
            v=self.field_at(h,self.times[-1:],self.depths[3:7])
            c=v.view(len(h),self.g,10,4)[:,:,3:7].flatten(2)
            aux=None
        channels=c.gather(2,self.output.expand(len(h),-1,-1))
        parts=channels*signed*weights[:,:,self.central]
        return parts.mean(1),parts,aux
