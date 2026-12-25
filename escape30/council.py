"""Transport of errors conditional on the measured record.

A forward map predicts a time strip. The terminal conditional law is
learned with supervision on the complete trajectory, using the three
preceding increments as additional targets for each latent path.
Only the single exterior row is observed at inference. Conditional
center and width are distinct objectives. The complete process can
run under one graph capture, without a second teacher fit.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import strong as S, orbit as O, channels as C
from .response import root,energy


class Candidates(S.Mirror):
    def __init__(self,mode,style,data=None):
        w=O.design(data,mode) if data is not None else torch.zeros(84,84)
        super().__init__("SymWide",mode,w)
        self.style=style
        self.k=8
        self.point=style=="PointRef"
        self.share=style in ("Back","JointLaw","Connected")
        self.detach=style not in ("Push","SameGrad","Sweep","JointLaw")
        self.exchange=style in ("Boost","Flow","Sensitivity","JointLaw","Refine")
        self.direct=style in ("Separate","NoPast","PointRef")
        self.register_buffer("past",self.core[None,:].expand(3,16)
                             -40*torch.arange(3,0,-1)[:,None])
        where=np.zeros(160,dtype=int)
        where[self.core.numpy()]=np.arange(16)
        self.register_buffer("inner",torch.tensor(where[self.restore.numpy()[:,self.core.numpy()]],
                                                dtype=torch.long))
        self.register_buffer("pairs",torch.triu_indices(self.k,self.k,1))
        if self.exchange:
            self.flow=nn.Linear(512,384)
            self.block=nn.Linear(168,192,bias=False)
            self.project=nn.Linear(192,160,bias=False)
        if self.point:return
        if self.direct:
            self.noise=nn.Sequential(nn.Linear(512,224),nn.SiLU(),nn.Linear(224,self.k*16))
        else:
            self.motion=nn.Sequential(nn.Linear(512,320),nn.SiLU(),
                                      nn.Linear(320,self.k*16*4))
            # One shared map turns each latent path into a correction.
            # Hidden truth enters the historical loss only.
            self.projected=nn.Linear(64,128)
            self.lag=nn.Linear(512,128)
            self.return_map=nn.Linear(128,16,bias=False)

    def advance(self,z,h):
        v=self.out(h)
        if self.exchange:
            a,b=self.flow(h).chunk(2,-1)
            base=self.block(z[:,:,:168])
            # Apply a context-dependent damped rotation to an innovation
            # in each pair of coarse/fine coefficients.
            c,d=base.chunk(2,-1)
            s,t=b.chunk(2,-1)
            k=.68*(s+.4*t).tanh()
            u=2./(1.+k.square())
            q,r=u-1.,k*u
            if self.style=="Sensitivity":r=r*0.
            out=torch.cat([c*q-d*r,d*q+c*r],-1)
            v=v+.112*self.project(out*torch.tanh(a))
        return v

    def outputs(self,x):
        z,f,norm=self.coordinates(x)
        h=self.read(z)
        r=self.advance(z,h)
        perm=self.restore[None].expand(len(x),-1,-1)
        y=r.gather(2,perm)*f*norm[:,None]
        center=y.mean(1)
        b=y.detach().index_select(2,self.core)
        t=b.mean(1)
        q=self.probe(torch.cat([h.detach().mean(1),t,t.abs(),
                                (b-t[:,None]).square().mean(1)],1))
        if self.point:return center,q,y,b,None
        latent=h if self.share else h.detach()
        if self.direct:
            offset=self.noise(latent).reshape(len(x),4,self.k,16)
            hist=None
        else:
            local=self.motion(latent).reshape(len(x),4,self.k,64)
            prev=local[:,:,:,:48]
            err=local[:,:,:,48:]
            u=self.projected(local)
            kernel=self.lag(latent).tanh()[:,:,None]
            # Split the directed response from the unexplained motion.
            # Both are conditioned on this observation alone.
            ca=self.return_map(u*kernel)
            offset=err+.52*ca
            hist=prev.reshape(len(x),4,self.k,3,16)
        index=self.inner[None,:,None,:].expand(len(x),-1,self.k,-1)
        scale=f*norm[:,None]
        pos=center if not self.detach else center.detach()
        particles=offset.gather(3,index)*scale[:,:,None]
        if hist is not None:
            v=hist.gather(4,index[:,:,:,None].expand(-1,-1,-1,3,-1))*scale[:,:,None,None]
            q0=pos.index_select(1,self.past.flatten()).reshape(-1,3,16)
            hist=v.mean(1)+q0[:,None]
        base=pos.index_select(1,self.core)
        particles=particles.mean(1)
        if self.style=="Centered":
            particles=particles-particles.mean(1,keepdim=True)
        motion=base[:,None]+particles
        return center,q,y,motion,hist

    def forward(self,x):
        p,q,y,b,h=self.outputs(x)
        if not self.training:
            return p,q
        parts=[q,y.flatten(1),b.flatten(1)]
        if h is not None:parts.append(h.flatten(1))
        return p,torch.cat(parts,1)


def loss(p,y,q,net):
    style=net.style
    if style=="PureLaw":
        train=C.objective(p,y,q[:,:6],net,pair=False)
    else:
        train=O.loss(p,y,q[:,:646],net)
    if net.point:
        return train
    # Detach the competing objective from global gradient clipping by
    # limiting its scale. The center still sees the exact direct loss.
    z=q[:,646:774].reshape(-1,8,16)
    t=y.index_select(1,net.core)
    times=energy(z,t,net.pairs)
    correction=times
    if not net.direct:
        past=q[:,774:].reshape(-1,8,3,16)
        target=y.index_select(1,net.past.flatten()).reshape(-1,3,16)
        a=torch.cat((past,z[:,:,None]),2)
        b=torch.cat((target,t[:,None]),1)
        if style=="Unsort":
            a=torch.cat([past.roll(1,1),z[:,:,None]],2)
        if style=="NoShift":
            a=a[:,:,1:]
            b=b[:,1:]
        err=energy(a.flatten(2),b.flatten(1),net.pairs)
        correction=.52*times+.48*err
        if style in ("Flow","Boost","Refine","Gradient"):
            slope=energy((a[:,:,1:]-a[:,:,:-1]).flatten(2),
                         (b[:,1:]-b[:,:-1]).flatten(1),net.pairs)
            correction=.78*correction+.22*slope
    if style=="Boost":
        u=p.index_select(1,net.core)
        train+=.22*(root(u-t,.0001)).mean()
    if style=="Refine":
        train+=.4*root(p-y,.001).mean()
    strength=.31 if not net.detach else .074
    return train+strength*correction.mean()


def build(mode,key,data=None):
    return Candidates(mode,key,data),loss
