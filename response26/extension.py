"""Continuation of a co-temporal response over a finite horizon.

A learned local regression carries the leading term. In the regular,
well-excited limit, the nonlinear extrapolation is second order in
the measured sampling scale. The two terms are trained from exactly
the same observations and strip labels as the equal-budget controls.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import strong as A
from . import synchronous as L, projected as M, harmonic as V, sibling as S
C,O,I,T,J,D=V.C,V.O,V.I,V.T,L.J,V.R

NAMES=("Join","Local","Lead","PairRate","NoShape","NoRate","NoLimit","Keep",
       "LinearClock","Slope","Curve","SoftClock","SharpClock","Free","Frozen",
       "Wide","Basic","Strong","Mean","Forced","Rotate","Proportional","Double",
       "Common","Cold","Split","NoPhase","NoScale","Wrong","Weight","Loud",
       "Echo","Pulse","Zero","PulseHigh","PulseBoth","Pair","Sharp","Field",
       "Relative","Center","Extra","Phase","Coarse","Response","Plain","Soft",
       "Old","Full","Pure","Physical","Critical","Constrained","Shallow","Slim")


class Net(A.Mirror):
    def __init__(self,name,mode,w,parts,data):
        super().__init__("Symmetric",mode,w)
        self.mode=mode
        self.name=name
        tri,self.lag,single,latest,previous,dt=J.locations(mode)
        for k,a in (("points",tri),("latest",latest),("single",single),("previous",previous)):
            self.register_buffer(k,torch.as_tensor(a,dtype=torch.long))
        self.register_buffer("step",torch.as_tensor(dt,dtype=torch.float32))
        self.register_buffer("parts",parts)
        self.synchronous=L.Present(mode,name,data)
        self.register_buffer("chart",V.windows())
        self.register_buffer("exchange",torch.tensor(S.exchange(),dtype=torch.float32))
        self.use_bank=name not in ("Basic","Old","Plain","Thin")
        if self.use_bank:
            self.read[0]=nn.Linear(424,384)
        if name=="Wide":
            self.read=nn.Sequential(nn.Linear(424,512),*(C.Unit(512)for _ in range(4)),
                        nn.LayerNorm(512),nn.Linear(512,384))
        self.probe=nn.Sequential(nn.Linear(384+80,224),nn.SiLU(),nn.Linear(224,9))
        if name in ("Pulse","PulseHigh","PulseBoth","Pair","Sharp","Field",
                    "Extra","Echo","Critical","Response","Coarse","Weight","Loud"):
            self.residual=nn.Sequential(nn.Linear(424,192),C.Unit(192),C.Unit(192),nn.LayerNorm(192),
                            nn.Linear(192,320),nn.SiLU(),nn.Linear(320,160))
        else:
            self.residual=None

    def descriptor(self,x):
        z,f,g=self.coordinates(x)
        if not self.use_bank:
            return z,f,g,z
        t=z[:,:,:84]
        b=z[:,:,252:253]
        a,d=self.parts.unbind()
        a=a.permute(1,0,2).reshape(84,252)
        d=d.permute(1,0,2).reshape(84,252)
        if self.name=="Cold":
            b=b*0.
        total,signal,bg=((1.-b)*(t@a)+b*(t@d)).chunk(3,2)
        if self.name=="Common":
            signal=bg
        u=torch.cat((z,total,signal),2)
        joint=torch.cat((z,total,bg),2) if self.name in ("Split","Pulse","PulseHigh","Critical") else u
        if self.name=="Forced":
            v=(x.index_select(1,self.previous)-x)/self.step.sqrt()
            v=v/(v.square().mean(1,keepdim=True)+1.e-6).sqrt()
            joint=torch.cat((z,total,O.project(v,self.map)*f),2)
        return joint,f,g,u

    def weight(self,x):
        return L.bridge(x,self)

    def predict(self,x):
        shape=self.name
        u,f,g,r=self.descriptor(x)
        context=self.read(u)
        def invert(v):
            return torch.gather(v,2,self.restore[None].expand(len(x),-1,-1))*f*g[:,None]
        raw=invert(self.out(context))
        rate=self.synchronous(x)
        if shape in ("Zero","NoLimit"):
            rate=rate*0.
        scale=.63
        if shape=="Double":
            scale=1.15
        if shape=="Soft":
            scale=.30
        local=rate.repeat(1,1,4)*scale
        clock=self.weight(x)
        if shape=="Old":
            clock=clock*0.+1.
        if self.residual is not None:
            change=invert(self.residual(r))
        else:
            change=raw*0.
        gain=.45 if shape!="Loud" else 1.
        v=clock[:,None]*raw+(1.-clock[:,None])*local
        contrast=change*clock[:,None]
        y=v+gain*contrast
        p=y.mean(1)
        def roi(q):
            return q.detach().index_select(-1,self.core)
        t=roi(p)
        spread=(roi(y)-t[:,None]).square().mean(1)
        w=roi(local.mean(1))
        rate=roi(contrast.mean(1))
        q=self.probe(torch.cat([context.detach().mean(1),t,t.abs(),spread,w,rate],1))
        return p,q,v,contrast,local,clock

    def forward(self,x):
        p,q,v,r,u,g=self.predict(x)
        return p,torch.cat([q,v.mean(1),r.mean(1),v.flatten(1)],1)

    def variants(self,x):
        p,q,v,r,u,g=self.predict(x)
        a,b=v.mean(1),r.mean(1)
        return {"base":a,"half":a+.5*b,"double":a+b,"local":u.mean(1)}


def loss(p,y,q,net):
    name=net.name
    s,m,g,views=q.split((9,160,160,640),1)
    v=views.view(-1,4,160)
    c=net.core
    a,b=D.contrast(p),D.contrast(y)
    ok=(a.detach()-b).index_select(2,c).square().mean(2)<b.index_select(2,c).square().mean(2)
    head=nn.functional.binary_cross_entropy_with_logits(
        s[:,6:].reshape(-1,4,3),ok[:,None].float().expand(-1,4,-1))
    err=m-y
    aux=((v-y[:,None]).square().mean(-1)+.005).sqrt().mean()
    energy=lambda t:O.contrast(t).square().mean((1,3))
    risk=energy(err[:,c])/energy(y[:,c]).clamp_min(.00008)
    risk=risk+.18*energy(err)/energy(y).clamp_min(.0002)
    value=risk[:,1:]
    weight=.31
    if name=="Mean":
        weight=0.
    if name in ("Basic","Join","Field","Old"):
        weight=.118
    if name in ("Strong","Pair","Pure","PulseHigh"):
        weight=.55
    if name in ("Sharp","Weight","Pulse","Critical","Echo"):
        weight=.21
    if name in ("Sharp","Pulse","Critical","PulseBoth","Response"):
        value=value*.35+value[:,:1]*.65
    out=C.objective(m,y,s[:,:6],net,pair=False)+.044*head+.13*aux+.033*risk[:,0].mean()
    out=out+weight*value.mean()
    if net.residual is None:
        return out
    update=g.detach()
    if name=="Echo":
        update=update*0.
    target=S.bellman(m.detach(),update,y,net.exchange,.90)
    mass=S.loss(g-target,c,target,floor=.00012)
    feedback=D.ratio(D.contrast(m.detach()+g),b,c,name,1)
    if name in ("Pulse","Critical","PulseBoth","Sharp"):
        feedback=feedback[:,:1]*.63+.37*feedback
    return out+.17*mass+.25*feedback.mean()


def build(mode,kind,data):
    name=kind.split(".")[-1]
    if name not in NAMES:
        raise ValueError(kind)
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Net(name,mode,w,d,data),loss
