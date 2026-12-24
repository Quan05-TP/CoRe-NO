"""A forecast against the least favorable compatible mean.

Solve for the action itself, at each spatial scale. For two endpoint
means the Euclidean projection onto their segment has a closed form.
Both the central mean and its alternative must be learned from the same
single exterior footprint. The conditional support set is a hypothesis,
not a confidence set inferred from hidden test observations.
"""
import numpy as np
import torch
from torch import nn
from . import affine as F, rays as R
O=F.O


def represent():
    x=np.arange(4)+.5
    d=np.cos(np.arange(4)[:,None]*x*np.pi/4.)
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    b=np.kron(d,d)
    i,j=np.indices((4,4))
    # Group constant, low spatial frequency, mid, high. Treat each of
    # the two axial directions alike within its band.
    tag=np.digitize((i*i+j*j).ravel(),[1,4,10])
    own=np.eye(4)[tag]
    assert np.allclose(b@b.T,np.eye(16))
    return torch.as_tensor(b,dtype=torch.double),torch.as_tensor(own,dtype=torch.double)


def action(left,right,basis,owner,scheme="Full"):
    # For each subspace minimize the maximum conditional regret
    # relative to zero. The unknown means may differ across subspaces.
    a=left@basis.T
    d=(right-left)@basis.T
    if scheme=="Global":
        owner=torch.ones_like(owner[:,:1])
    elif scheme=="Diagonal":
        owner=torch.eye(16,device=owner.device,dtype=owner.dtype)
    norm=d.square()@owner
    slope=-(a*d)@owner
    ratio=(slope/torch.where(norm>0.,norm,torch.ones_like(norm))).clamp(0.,1.)
    coeff=a+d*(ratio@owner.T)
    return coeff@basis,ratio


def evidence(E,law,values,props,t,alternative):
    # Integrate unknown reporting level and scale. A launch is admissible
    # only relative to a spatially rough or drifting explanation.
    train,wave,drift,decay=E.unbind(1)
    def soft(z):
        return torch.sigmoid(z)[:,None]
    wave_gate=soft((wave-torch.max(torch.max(train,drift),decay)-8.)/3.2)
    local=soft((drift-decay-5.)/3.5)*soft((props[:,2]-1.38)/.16)
    # Require coherent slow motion for a long spatial roll.
    ambient=soft((train-48.)/6.)*soft((train-decay+1.)/4.)
    regular=soft((train-drift+11.)/5.)
    admitted=ambient*regular
    if alternative=="NoSupport":
        admitted=admitted*0.+1.
    if alternative=="NoWave":
        wave_gate=wave_gate*0.
    if alternative=="NoDrift":
        local=local*0.
    transfer=local*(1.-t)
    base=t*admitted+(1.-t)*(1.-local)
    null=(1.-wave_gate)*(1.-transfer-base)
    mass=torch.cat(((1.-wave_gate)*base,wave_gate,(1.-wave_gate)*transfer,null),1)
    return mass


def bounded(mu,maximum):
    norm=mu.square().mean(-1,keepdim=True).sqrt()
    return mu*torch.minimum(torch.ones_like(norm),maximum/norm.clamp_min(1.e-28))


class Rule(nn.Module):
    def __init__(self,mode,data,style):
        super().__init__()
        self.style=style
        self.candidates=R.Context(mode,data,style)
        b,own=represent()
        self.register_buffer("basis",b)
        self.register_buffer("owner",own)
        grid=R.K.geometry(mode)[:75]
        index=np.stack([np.flatnonzero((grid==[i,j,-1]).all(1)) for i,j,t in grid if t==0])
        self.register_buffer("older",torch.from_numpy(index.flatten().astype(np.int64)))
        self.register_buffer("now",torch.from_numpy(np.flatnonzero(grid[:,2]==0).astype(np.int64)))

    def cues(self,x):
        a=x.double()
        rate=(a.index_select(1,self.now)-a.index_select(1,self.older))
        rate=rate.square().mean(1,keepdim=True).sqrt()
        score,pred=self.candidates(x)
        e,u,d,props=self.candidates.distribution(score,pred)
        return e,u,d,props,rate

    def forward(self,x,net,t,weak):
        return self.forecast(*self.cues(x),net,t,weak)

    def forecast(self,e,u,d,props,rate,net,t,weak):
        name=self.style
        t=t.double()
        p=net.double()
        alt=weak.double()
        mass=evidence(e,u,d,props,t,name)
        wave=bounded(u[:,1],rate*3.)
        drift=bounded(u[:,2],rate*1.8)
        if name=="NoBand":
            drift=drift.mean(-1,keepdim=True).expand_as(drift)
        if name=="Diffuse":
            p=u[:,0]
        if name=="Max":
            mass=nn.functional.one_hot(mass.argmax(1),4).to(p)
        base=mass[:,:1]*p+mass[:,1:2]*wave+mass[:,2:3]*drift
        # Use a second mean with different allocations of probability.
        # Only coherent changes present in both are eligible for a
        # positive guaranteed improvement in the modeled subspace.
        weight=mass[:,0:1]
        confidence=mass[:,:3].square().sum(1,keepdim=True)
        eps=.32
        if name=="Small":
            eps=.16
        if name=="Large":
            eps=.55
        if name=="Hold":
            eps=1.
        blend=1.-eps
        source=blend*p+eps*alt
        stability=.50+.50*confidence
        second=weight*source*stability
        second=second+mass[:,1:2]*wave+mass[:,2:3]*drift*stability
        if name=="Control":
            second=base
        out,ratio=action(base,second,self.basis,self.owner,name)
        if name=="NoCorrection":
            out=p
        if name=="Shrink":
            out=.77*weight*p+mass[:,1:2]*wave+mass[:,2:3]*drift
        if name=="Average":
            out=.5*(base+second)
        if name=="Alternative":
            out=second
        info=torch.cat([e,props,mass,t,rate,confidence,ratio.mean(1,keepdim=True)],1)
        return out,base,second,info
