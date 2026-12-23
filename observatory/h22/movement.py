"""Split equilibrium, texture and motion in the observation space.

Compute three nested orthogonal projections with the actual sampling
measure, and reconstruct the signed increment in the *motion* unit.
The static vertical profile is fitted using the observed sites only.
"""
import torch
from torch import nn
import numpy as np
from ..h15 import coherence,operator,orbit
from ..h15.source import rms
from ..h17 import propagation as P,ascent
from . import bank as B,projected

def projections(plan):
    a,b,t=plan.T
    n=len(t)
    def projection(x):
        m=np.asarray(x).reshape((n,-1))
        return m@np.linalg.pinv(m)
    # Station means include the equilibrium. Temporal deviations include
    # the linear-in-time and nonlinear components.
    unique,c=np.unique(plan[:,:2],axis=0,return_inverse=True)
    A=np.eye(len(unique))[c.flatten()]
    I=np.eye(len(plan))
    h=projection(np.column_stack([np.ones(n),b]))
    s=projection(A)
    f=projection(np.hstack([A,A*t[:,None]]))
    g=projection(np.ones(n))
    profile=h-g
    texture=s-h
    velocity=f-s
    curvature=I-f
    mats=[profile,texture,velocity,curvature]
    return np.stack(mats)

def makeplan(mode):
    plan=B.geometry(mode)[0]
    nc=8 if mode=="Twelve"else 4
    return plan,nc

def split(z,proj):
    # Projection matrices are symmetric. Useful also for exact diagnostics.
    return (z@proj).reshape(len(z),4,75)

OPTIONS=("Moving","Affine","Levels","Time","Causal","Linear","Units","Shared","Loose","Direct","Fused","Hybrid","NoSpeed","Separated","NoLaw")

class Movement(ascent.Flow):
    def __init__(self,mode,fit,kind="Moving",h=112,k=24,depth=3):
        if kind not in OPTIONS:raise ValueError(kind)
        plan,g=makeplan(mode)
        super().__init__(plan,fit,g,"Free",h,k)
        self.layers=self.layers[:depth]
        self.variant=kind
        self.entry=nn.Linear(6*self.s+20,h)
        self.register_buffer("splitter",torch.tensor(np.concatenate(projections(plan),axis=1),dtype=torch.float32))
        self.mix=nn.Sequential(nn.Linear(20,48),nn.SiLU(),nn.Linear(48,4*8))
        self.mix[-1].bias.data.zero_()
        self.mix[-1].weight.data.mul_(.1)
        self.adjust=nn.Sequential(nn.Linear(20,32),nn.SiLU(),nn.Linear(32,1))
        self.adjust[-1].bias.data.zero_()
        self.adjust[-1].weight.data.mul_(.1)
        del self.enc,self.redirect
        self.action=None

    def preparation(self,z):
        a=split(z,self.splitter)
        sizes=rms(a)
        delta=rms(z@self.rate)
        pilot=rms(z[:,:8]-z[:,8:16])
        allc,w=P.groups((z@self.filter).reshape(len(z),4,75))
        info=torch.cat((sizes[...,0],delta,pilot,w),1)
        info=torch.cat((info,.22*torch.log(info+.00001)),1)
        static,rough,drift,bend=(a/(sizes+.000025)).unbind(1)
        ext,f,r,t=allc.unbind(1)
        base=torch.stack([z,rough,drift,bend],1)
        if self.variant=="Levels":base=torch.stack([z,rough*0,drift,bend],1)
        if self.variant=="Time":base=torch.stack([z,rough,drift,bend*0],1)
        if self.variant=="Causal":base=torch.stack([z,.62*(f-r)+.36*ext,(t+f+r)*.47+.30*ext,drift],1)
        if self.variant=="Linear":base=torch.stack([z,rough,drift*0,bend*0],1)
        if self.variant in ("Direct","Fused","Hybrid"):
            base=torch.stack([z,rough,drift+.31*ext,bend+.30*(f-r)],1)
        v=self.mix(info).reshape(len(z),4,8)
        if self.variant=="Separated":v=v*0
        innovations=base+.41*v.tanh()@torch.cat((a/(sizes+.000025),allc),1)
        # Interpolate between motion and total variation only if motion is fast.
        a=torch.sigmoid(self.adjust(info))
        r=(pilot+.000004).pow(.72)*(delta+.000004).pow(.28)
        if self.variant in ("Levels","Time","Causal","Linear","Moving","Fused","Separated"):
            gain=r*torch.exp(1.48*(a-.5))
        elif self.variant in ("Affine","Hybrid","Direct"):gain=(delta+.002).pow(.73)
        elif self.variant=="NoSpeed":gain=r*0.+.28
        else:gain=(r+.000012).pow(.69+.31*a)
        return innovations,info,gain
    def encode(self,z):
        s,info,gain=self.preparation(z)
        v=(s@self.mat).reshape(len(z),4,self.g,self.s).transpose(1,2).flatten(2)
        # Append a spatially oriented rate of change for each repeated measurement.
        a=split(z,self.splitter)
        d=a[:,2]+a[:,3]
        motion=(d/(rms(d)+.000005)@self.mat).view(len(z),self.g,self.s)
        h=self.entry(torch.cat((v,motion,self.mask.expand(len(z),-1,-1),
                             info[:,None].expand(-1,self.g,-1)),2))
        for layer in self.layers:h=layer(h)
        return h,gain[:,None]

def objective(m,z,y,n,weight=.36):
    p,_,f=m.decode(*m.encode(z),n)
    v=y[:,:16]
    rate=rms(z[:,:8]-z[:,8:16])
    def loss(a,b,r):
        # Floor tied to a *measured* recent variation, smooth for slow trajectories.
        u=.16*torch.sqrt((r+.00001).clamp(.00002,.8))+.15*r
        if m.variant in ("Affine","Direct","Loose"):u=.25+0.*u
        return (rms(a-b)/(u+rms(b))).mean()
    base=loss(p,v,rate)
    if n:
        a=f.view(n,5,100)
        t=y[-n:,16:516].reshape_as(a)
        r=rate[-n:,None]
        base=base+.29*loss(a,t,r)+.0725*loss(a[:,2:]-a[:,1:-1],t[:,2:]-t[:,1:-1],r)
    return base
