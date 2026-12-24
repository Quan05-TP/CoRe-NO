"""Single-trace field model and controls for the transfer rule.

Each model sees a 75-scalar history in one measurement convention.
Reflect the observations into four physical frames. In each frame the
same network estimates a conditional field. A second signed output
propagates its errors through the strip. The physical actions are chosen
after undoing orientation, using competing predictions of hidden motion.
"""
import numpy as np
import torch
from torch import nn
from . import affine as F, robust as B

A,C,O,M,V=F.A,F.C,F.O,F.M,F.V
READOUTS=("Mirror","Direct","Unpaired","Strong","WideDirect")


def adjust(mean,s,prior,net,conf,variant):
    # Gain through space in a fixed first-quadrature orientation.
    if variant=="None":
        return mean
    action=(mean-prior)@net.chart.T
    weight=conf.index_select(1,net.edges.right).view(-1,128,6)*net.edges.sgn
    if variant=="Axial":
        weight=weight*net.sign2.ne(0)
    if variant=="Real":
        weight=weight*net.sign1.ne(0)
    incoming=action.index_select(1,net.edges.left).view(-1,128,6)
    trans=torch.nn.functional.pad((weight*incoming).sum(2),(32,0))
    return mean+s*(trans@net.chart)


class Source(F.Model):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        self.style=name
        self.core=self.core.long()
        self.coeff=.43
        if name=="Low":
            self.coeff=.12
        if name in READOUTS:
            self.coeff=0.
        self.active=name in ("Polar","Real","Axial","PolarStrong")
        if name in ("Unpaired","Mirror","Strong"):
            self.read[0]=nn.Linear(256,384)
        if name=="WideDirect":
            self.read=nn.Sequential(nn.Linear(256,512),*(C.Unit(512) for _ in range(4)),
                                    nn.LayerNorm(512))
            self.out=nn.Sequential(nn.Linear(512,1024),nn.SiLU(),nn.Linear(1024,160))
            self.narrow=nn.Linear(512,384)
        self.rule=B.Rule(mode,data,name)

    def extract(self,x):
        if self.style not in ("Unpaired","Mirror","Strong","WideDirect"):
            return super().extract(x)
        z,f,g=self.coordinates(x)
        h=self.read(z)
        raw=self.out(h)
        if self.style=="WideDirect":
            h=self.narrow(h)
        idx=self.restore[None].expand(len(x),-1,-1)
        return torch.gather(raw,2,idx)*f*g[:,None],g,h

    def features(self,x):
        a,r=F.canonical(x)
        p=self.probability(a)
        u=.075*a+.5*p
        return u,r/.075

    def details(self,x):
        u,mult=self.features(x)
        views,g,h=self.extract(u)
        w=self.edges(h[:,0])
        l,b=self.spectral(h[:,0])
        t=self.bridge(x)
        local=.55*self.synchronous(u).mean(1).repeat(1,4)
        m=views.mean(1)
        if self.active:
            correction=adjust(m,.3 if self.style!="PolarStrong" else .7,local,self,w,self.style)
            views=views+(correction-m)[:,None]
            m=correction
        if self.style=="Fixed":
            t=t*0.+1.
        raw=t*m+(1.-t)*local
        def roi(z):
            return z.detach().index_select(-1,self.core)
        spread=(roi(views)-roi(m)[:,None]).square().mean(1)
        power=((b.square()*l.detach().exp())@self.spatial)*g.square()
        s=self.probe(torch.cat([h.mean(1).detach(),roi(raw),roi(raw).abs(),spread,
                                roi(m),roi(local),roi(power.log1p())],1))
        return (raw*mult,s,m*mult,views*mult[:,None],w,l,(g*mult).clamp_min(1.e-7),
                t,local*mult)

    def propose(self,x):
        raw,s,m,v,w,l,g,t,r=self.details(x)
        core=lambda z:z.index_select(-1,self.core)
        a=core(raw)/40.
        q=torch.cat([s,m,v.flatten(1),w,l,g],1)
        if self.training:
            return raw,q,None
        e,u,d,props,rate,delta=self.rule.cues(x)
        weak=t*u[:,0]+(1.-t)*core(r).double()/40.
        result,base,alt,info=self.rule.forecast(e,u,d,props,rate,delta,a,t,weak)
        final=raw.index_copy(1,self.core,(result*40.).to(raw))
        return final,q,torch.cat([a.double(),base,alt,weak,info],1)

    def forward(self,x):
        return self.propose(x)[:2]

    def variants(self,x):
        # No held-out list or another case is used to make these choices.
        p,q,info=self.propose(x)
        if info is None:
            return {"raw":p}
        return {"unfiltered":p.index_copy(1,self.core,info[:,:16].to(p)*40.)}


def loss(p,y,q,net):
    if net.style in READOUTS:
        # Use the identical common scale, angular classifier, clock,
        # fill-in operator, analytical priors and transfer rule in the
        # direct mirror control. No propagation likelihood.
        s,m,v,_,_,_=q.split((9,160,640,384,160,1),1)
        v=v.view(-1,4,160)
        a=C.objective(m,y,s,net,pair=False)
        view=((v-y[:,None]).square().mean(-1)+.005).sqrt().mean()
        if net.style=="Unpaired":
            return a+.13*view
        r=A.Z.relative(m-y,y,net)
        coeff={"Strong":.31,"Unpaired":0.}.get(net.style,.118)
        return a+.13*view+.033*r[:,0].mean()+coeff*r[:,1:].mean()
    return A.objective(p,y,q,net)


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Source(name,mode,w,d,data),loss
