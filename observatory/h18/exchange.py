"""Condition a space-time propagation on which interfaces can transmit.

A single trace-conditioned measurement map launches complex carriers
into a sparse dictionary. A carrier stays in its path until it leaves
the masked square. Component gates share evidence across wavelengths.
Each temporal frequency depends jointly on its normal wavenumber and
a learned travel rate. Inference observes neither labels nor field tags.
"""
import math
import torch
from torch import nn
from ..h15 import operator,reader,orbit,coherence,innovation
from ..h15.source import rms
from ..h17 import ascent,propagation as P
from . import advance as A,aperture,revision

class Coupled(nn.Module):
    def __init__(self,h,kind,k=40):
        super().__init__()
        self.kind=kind
        self.k=k
        v,r=A.initialize(k)
        self.emit=nn.Linear(h,4*k)
        self.estimate=nn.Linear(h,6*k)
        self.emit.weight.data.mul_(.21)
        self.emit.bias.data.zero_()
        self.estimate.weight.data.mul_(.11)
        self.estimate.bias.data.zero_()
        self.mode=nn.Parameter(v.clone())
        self.drift=nn.Parameter(torch.zeros_like(r))
        self.clock=nn.Parameter(torch.zeros_like(r))
        self.theta=nn.Parameter(torch.full((k,),.27))
        self.spread=nn.Parameter(torch.full((k,2),-1.45))
        # Mean square inverse penetration length and distance.
        signs=torch.sign(r)
        vel=torch.linspace(.11,.52,k)
        temporal=torch.where((torch.arange(k)%2==0)[:,None],1.,-1.)
        operator.register(self,dict(rad=r,sign=signs,grid=torch.arange(10)+1.,
            transverse=torch.tensor([1,2,3,2,5,4,8,9])[torch.arange(k)%8].float()/10*math.pi,
            time=torch.tensor([-3.,-1.,0.,1.,2.]),vel=vel,way=temporal,
            sw=torch.tensor([1.,.48,0.]),tw=torch.tensor([1.,.43,.16])))

    def physics(self):
        # Shared eigenvectors define normal transfer. Two-scale mixing
        # is a rotation. Damping is positive and learned.
        k=self.rad+.73*self.drift.tanh()
        beta=torch.nn.functional.softplus(self.spread)*.17
        d=self.grid
        if self.kind=="Flat":d=torch.ones_like(d)
        ratio=self.sw
        f=k[None,:,:,None]*ratio[:,None,None,None]*d
        z=A.unit(f)*torch.exp(-beta[...,None]*d)[None,:,:,:,None]
        # Project two incoming components into eigenmodes. Then sense the
        # transmitted field in the original transverse basis.
        theta=self.theta
        if self.kind=="Separate":theta=theta*0.
        c,s=theta.cos()[:,None],theta.sin()[:,None]
        v,u=self.mode.unbind(1)
        inc=torch.stack((v*c+u*s,u*c-v*s),1)
        normal=inc[None,:,:,:,None,None]*z[:,:,:,None]
        x,y=normal.unbind(2)
        c,s=(w[None,:,:,None,None] for w in (c,s))
        templates=torch.stack([x*c-y*s,x*s+y*c],2)
        dictionary=torch.stack([templates[...,0],-templates[...,1]],3)
        # The instantaneous phase includes the transverse energy. In
        # addition to signed travel, a local residual captures dispersion.
        side=torch.stack([(torch.arange(self.k,device=k.device)%4)*math.pi/10.,
                          self.transverse],-1)
        line=(k.square()+side.square()+1.e-5).sqrt()
        bias=line*self.vel[:,None]*self.way
        if self.kind=="Untied":bias=self.rad.abs()*self.vel[:,None]*self.way
        freq=bias+.44*self.clock.tanh()
        return dictionary.flatten(0,3).flatten(1)/math.sqrt(self.k),freq

    def coefficients(self,h,w):
        a=self.emit(h).reshape(*h.shape[:2],self.k,2,2)
        signal=self.estimate(h).reshape(*h.shape[:2],self.k,6)
        scale,split,delta=signal.split((3,1,2),-1)
        paths=torch.softmax(scale,-1).transpose(-1,-2)
        if self.kind=="Uniform":paths=paths*0.+1./3
        if self.kind=="Single":
            v=paths[...,0,:]*0.
            paths=torch.stack([v+1.,v,v],2)
        a=a[:,:,None]*paths[...,None,None]
        rot=split.squeeze(-1).tanh()*.85
        if self.kind=="Separate":rot=rot*0.
        if self.kind=="Fixed":delta=delta*0.
        w=w+.93*delta.tanh()
        freq=w[:,:,None]*self.tw[:,None,None]
        return a,rot,freq,paths

    def propagate(self,a,r,f,t):
        z=A.shift(a[:,:,None],r[:,:,None,None],f[:,:,None]*t[:,None,None,None])
        return z.flatten(3)

    def forward(self,x,amount):
        q,w=self.physics()
        a,r,f,_=self.coefficients(x,w)
        final=self.propagate(a,r,f,self.time[-1:]).squeeze(2)@q
        if not amount:return final,None
        u=self.propagate(a[-amount:],r[-amount:],f[-amount:],self.time[:-1])@q
        return final,torch.cat([u,final[-amount:,:,None]],2).flatten(2)


class Exchange(aperture.Aperture):
    """A single decoder with the same observation basis in every arm."""
    def __init__(self,name,data,kind,h=192,k=40):
        super().__init__(name,data,kind,h,48)
        self.advance=Coupled(h,kind,k)
        self.common=revision.Shared(reader.geometry(name))

    def revision(self,z,field,target,tag):
        return revision.Relay.revision(self,z,field,target,tag)
def build(name,kind,data):return Exchange(name,data,kind)
