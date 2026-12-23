"""Separate exact trace constraints from ambiguity within the same fiber.

Let A and B map latent bank coefficients to measured differences and
hidden increments. P=A^dagger A, Q=I-P. Every solution has a determined
part A^dagger x and an ambiguity Qh. Learn a prior for h. Draw competing
responses from Q only, hence disallow a disagreement explained by the
measured time differences. A shared taper can discard unstable
directions. Only the Exact arm requires zero measurement residual.
The feature encoder also
sees absolute spatial contrasts, which A alone does not constrain.
"""
import math
import torch
from torch import nn
from . import ray,arrival,scenarios
from ..h15 import reader,operator


def factors(name,g,sign,order,k):
    d=ray.maps(reader.geometry(name),g,k)
    def table(v):
        return ray.real_table(d[v].double(),d["template"].double(),
                d["spectrum"].double(),torch.linspace(-.4,.4,k).double())
    # Use the orthogonal Euclidean minimum-norm inverse of the joint
    # representation, stacking all orientations. The same transform
    # maps each local solution into the physical field.
    f=sign[:,None,None].double()/math.sqrt(g)
    A=(table("obs")*f).transpose(0,1).flatten(1)
    B=(table("aim")[order]*f).transpose(0,1).flatten(1)
    u,s,v=torch.linalg.svd(A,full_matrices=False)
    if s.min()<.0001:raise ValueError("rank")
    Y=B@v.T
    short=Y/s@u.T
    null=B-Y@v
    # Orthonormal compression to a 128-dimensional family. Map loadings
    # back into the original bank for the all-site consistency check.
    _,_,r=torch.linalg.svd(null,full_matrices=False)
    H=128
    R=r[:H]
    return A,B,R,short,null,d["meter"],s


def maps(name,g,sign,order,k):
    A,B,R,T,N,L,s=factors(name,g,sign,order,k)
    # All compressed fields remain in the null family. Bound the decoder
    # scale to avoid large steps when a singular direction is strong.
    u,sv,v=torch.linalg.svd(A,full_matrices=False)
    return dict(modes=(R@N.T).float(),control=(v@B.T).float(),
                rows=(L.double()@u/sv).float(),sv=s.float())


class Fiber(arrival.Arrival):
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,kind,data,h,k)
        operator.register(self,maps(name,self.g,self.sign,self.order,self.k))
        del self.wave,self.speed,self.step
        self.trim=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,len(self.sv)))
        self.feature=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,160),nn.SiLU(),nn.Linear(160,128))
        self.propose=nn.Linear(128,3*128)
        self.weight=nn.Linear(128,3)
        self.direct=nn.Linear(128,len(self.sv))
        self.adjust=nn.Linear(128,128)
        for layer in (self.propose,self.direct,self.adjust):
            layer.weight.data.mul_(.38)
            layer.bias.data.zero_()
        self.trim[-1].bias.data.fill_(-.3)

    def infer(self,h,z,scale,full=True):
        b=len(h)
        mean=h[:,0]+.39*h.mean(1)
        # Measured increments use the same unit as the input trace.
        # The product of filter and taper is bounded as sv -> 0.
        x=z@self.rows
        ridge=(.06+.79*self.trim(mean).sigmoid()).square()
        p=self.sv.square()/(self.sv.square()+ridge)
        if self.rule=="Exact"or self.action=="exact":p=0.*p+1.
        if self.rule=="Blind"or self.action=="blind":p=0.*p
        if self.rule=="Static"or self.action=="static":p=self.sv.square()/(self.sv.square()+.16)
        f=self.feature(mean)
        v=self.propose(f).view(b,3,-1)
        if self.rule=="Single"or self.action=="single":v=v*0.
        a=v+self.adjust(f)[:,None]
        c=x*p
        extra=self.direct(f)
        if self.rule!="Untied"or self.action=="restrict":extra=0.*extra
        c=c+extra*scale[:,0]
        if self.action=="negate":c=-c
        if self.action=="only":a=0.*a
        if self.action=="roll":a=a.roll(1,-1)
        if self.action=="invert":a=-a
        D,E=self.control,self.modes
        if not full:D,E=D[:,self.central],E[:,self.central]
        paths=(c@D)[:,None]+(a@E)*scale
        w=self.weight(f).softmax(-1)
        if self.rule=="Equal"or self.action=="equal":w=w*0.+1./3
        if self.action=="switch":w=w.roll(1,-1)
        q=paths[:,:,self.central] if full else paths
        t=scenarios.median(q,w,4)
        if self.rule=="Mean"or self.action=="mean":t=w
        return scenarios.combine(paths,t),paths,w,t

    def encode(self,z):
        h,scale=super().encode(z)
        return (h,z),scale

    def decode(self,state,scale,count=0):
        q,r,w,t=self.infer(*state,scale,bool(count))
        v=q[:,self.central]if count else q
        c=r[:,:,self.central]if count else r
        return v,c,q[-count:]if count else None

    def components(self,z):
        state,s=self.encode(z)
        q,r,_,p=self.infer(*state,s,False)
        return q,r,p.unsqueeze(-1).expand_as(r)

    def observed(self,z):
        state,s=self.encode(z)
        _,q,w,_=self.infer(*state,s,False)
        return q,w

    def learning(self,z,y,count):
        state,s=self.encode(z)
        v,q,w,_=self.infer(*state,s,True)
        loss=scenarios.energy(q[:,:,self.central],w,y[:,:16])
        aux=scenarios.energy(q[-count:],w[-count:],y[-count:,16:516])
        loss=(loss/(.25+s.flatten())).mean()+.4*(aux/(.25+s[-count:].flatten())).mean()
        if self.rule=="Point":loss=loss*0.
        return v,.42*loss
