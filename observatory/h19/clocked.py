"""One repeated observation controls a distribution of propagation filters.

Use the exterior current as an independent physical coordinate where it
can be measured. Elsewhere the prior remains sign-ambiguous. Integrate
over several scales through a diagonal-phase transform in the rotated
two-mode basis. Only one frame of features is built for a query.
"""
import math
import torch
from torch import nn
from ..h15 import reader,operator
from ..h17 import propagation as P
from ..h18 import blend
from . import geometry,flux


class Clocked(blend.Dual):
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,data,"Free",h)
        del self.map
        self.k,self.rule=k,kind
        self.action=None
        q,f=P.harmonics(k)
        p=P.locations()
        a=flux.sampling(reader.geometry(name),self.g)
        # The legal measured current can only determine a direction
        # on a two-row aperture. A missing row implies zero prior.
        have=(a[:,:,:,].abs().sum(-1)[:,:,3].sum(-1)>0.).float()
        F=(math.pi/10*q.T[:,:,None]*p[:,1]).cos()
        # Shared speed spectrum with a factor-two dilation.
        operator.register(self,dict(times=p[:,0],dist=p[:,2],trans=F,leg=f.T,
                          read=a.flatten(0,2).T,both=have,ratio=torch.tensor([1.,.54])))
        self.incident=nn.Linear(h,4*k)
        self.route=nn.Linear(h,5*k)
        self.conditions=nn.Sequential(nn.Linear(8,48),nn.SiLU(),nn.Linear(48,5*k))
        self.phase=nn.Parameter(torch.zeros(2,k))
        self.period=nn.Parameter(torch.zeros(k))
        self.dilation=nn.Parameter(torch.zeros(k))
        self.spin=nn.Parameter(torch.full((k,),.38))
        for layer in (self.incident,self.route,self.conditions[-1]):
            layer.weight.data.mul_(.25)
            layer.bias.data.zero_()

    def encode(self,z):
        h,r=super().encode(z)
        u=flux.estimates(z,self.read,self.g)
        return (h,u),r

    def kernel(self):
        # Mixed basis, identical before and after transport at zero depth.
        # R⁻¹ diag(cos Δ) R and R⁻¹ diag(sin Δ) R admit a compact expansion.
        # Keep θ, phase and clock shared across traces. Condition only
        # the signed directional amplitudes and the scale weights.
        q=self.leg[:2].abs()+.24*self.phase.tanh()
        r=self.leg[2]+.29*self.period.tanh()
        t,d=self.times,self.dist
        if self.rule=="Flat"or self.action=="flat":d=0.*d
        if self.rule=="Frozen"or self.action=="frozen":t=0.*t
        if self.action=="reverse":d=-d
        w=self.ratio[:,None]*r
        if self.rule=="Single"or self.action=="single":w=w[:1].expand_as(w)
        m=w[:,:,None]*t
        scale=torch.sinc(w/(2.*math.pi))[:,:,None]
        a=m.cos()*scale
        b=m.sin()*scale
        f=torch.stack((a,-b,b,a),1)
        k=q[None]*self.ratio[:,None,None]
        if self.rule=="Single"or self.action=="single":k=k[:1].expand_as(k)
        y=k[:,:,:,None]*d
        c,s=self.spin.cos(),self.spin.sin()
        if self.rule=="Separate"or self.action=="separate":
            c,s=1.+0.*c,s*0.
        u,v=self.trans.unbind(0)
        basis=torch.stack([c[:,None]*u+s[:,None]*v,c[:,None]*v-s[:,None]*u],0)
        dam=torch.exp(-.095*self.dilation.sigmoid()[:,None]*self.dist)
        part=torch.stack([y.cos(),y.sin()],1)
        space=(part*basis*dam).repeat_interleave(2,1)
        result=f[:,:,None]*space
        return result.flatten(0,3)/math.sqrt(self.k)


    def amplitudes(self,h,u):
        n,g=h.shape[:2]
        if self.rule=="Blind"or self.action=="blind":u=u*0.
        a=self.incident(h).reshape(n,g,2,2,self.k)
        h1,h2=a.unbind(3)
        c,s=self.spin.cos(),self.spin.sin()
        if self.rule=="Separate"or self.action=="separate":
            c,s=1.+0.*c,s*0.
        a=torch.stack([c*h1+s*h2,c*h2-s*h1],3)
        logits=self.route(h)+self.conditions(u)
        v=logits.view(n,g,5,self.k)
        w=v[:,:,:2].softmax(2)
        signed=v[:,:,2:4]
        if self.rule=="Even"or self.action=="even":signed=signed*0.
        free=signed.tanh()
        # Pool between the current-based direction and the inferred
        # direction. On a single row, no current is imputed.
        alpha=v[:,:,4:5].sigmoid()*self.both[None,:,None,None]
        sense=u[:,:,None,:1]
        if self.rule=="NoFlow"or self.action=="noflow":alpha=0.*alpha
        if self.rule=="Even"or self.action=="even":alpha=0.*alpha
        if self.action=="invert":sense=-sense
        r=free*(1.-alpha)+sense*alpha
        b=a*r.unsqueeze(2)
        return (w[:,:,:,None,None,:]*torch.cat([a,b],2).unsqueeze(2)).flatten(2)

    def decode(self,state,scale,count=0):
        v=self.amplitudes(*state)
        d=self.kernel()
        signed=scale*self.sign[None,:,None]
        y=v@d[:,self.central]
        parts=y.gather(2,self.output.expand(len(v),-1,-1))*signed
        aux=None
        if count:
            f=v[-count:]@d
            aux=(f.gather(2,self.order.expand(count,-1,-1))*signed[-count:]).mean(1)
        return parts.mean(1),parts,aux
