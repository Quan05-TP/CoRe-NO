"""Estimate the observable field in a nested sigma-algebra of measurements.

A stage may access a later sensor only in its own contribution and
consequent layers. Each stage predicts the strip from its available
values, so the increments have a unique population target under L2.
The last stage shares a high-capacity trunk with all earlier stages.
"""
import numpy as np
import torch
from torch import nn
from . import affine as F
A,C,O,M,V=F.A,F.C,F.O,F.M,F.V


def sets(mode,key):
    grid=A.I.sites()[A.I.arrays()[mode]]
    pos=np.arange(75)
    prev=pos.copy()
    for j,(a,b,t) in enumerate(grid):
        if t==0:
            prev[j]=np.flatnonzero((grid==[a,b,-1]).all(1))[0]
    # Fine-measurement set comprises later readings on the interleaved
    # transverse grid. The two steps also partition the total value of
    # the last frame into repeated and new measurements.
    mid=prev.copy()
    mid[:8]=pos[:8]
    if key=="Mirror":
        mid=np.where((grid[:,2]==0)&(pos>=8),pos,prev)
    idx=np.stack([prev,mid,pos])
    return torch.as_tensor(idx,dtype=torch.long)


class Response(F.Model):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        self.register_buffer("sets",sets(mode,name))
        self.style=name
        if name in ("Small","Quick","Slender"):
            width=320 if name=="Small" else 256
            blocks=2 if name=="Quick" else 3
            self.read=nn.Sequential(nn.Linear(424,width),*(C.Unit(width)for _ in range(blocks)),
                                    nn.LayerNorm(width),nn.Linear(width,384))
        self.transport=A.F.Transport({"NoPhase":"NoPhase","NoBand":"NoBand"}.get(name,"Flow"))
        self.progress=nn.Linear(384,2)

    def native(self,x):
        j=self.sets
        if self.style=="Double":
            j=self.sets[::2]
        use=j.size(0)
        stack=x.index_select(1,j.flatten()).reshape(-1,use,75)
        raw=stack.reshape(-1,75)
        u,r=self.standard(raw)
        v,g,h=self.extract(u)
        q=h.view(len(x),use,4,384)
        b=(v*r[:,None]).view(len(x),use,4,160)
        v=b[:,-1]
        a=b.mean(2)
        if self.style in ("One","NoPhase","NoBand","Separate","Slow","Deep"):
            # Only a predicted *gain from new evidence* propagates.
            # The coarse response is anchored by its own prediction.
            pred=a[:,-1]
            motion=(pred-a[:,0])@self.chart.T
            h1=q[:,-1,0]
            if self.style=="Deep":
                h1=h1-q[:,0,0]
            w=self.transport(h1)
            y=self.transport.apply_edges(w,motion)
            mult=.065 if self.style=="Slow" else .16
            if self.style=="Separate":
                mult=0.
            adjust=nn.functional.pad(y,(32,0))@self.chart*mult
            v=v+adjust[:,None]
        return v,q,(g*r).view(len(x),use)[:,-1:],u.view(len(x),use,-1)[:,-1],r.view(len(x),use)[:,-1:],a

    def decode_all(self,x):
        v,h,g,u,r,a=self.native(x)
        m=v.mean(1)
        t=V.Observer.bridge(self,u)
        h0=h[:,-1]
        local=.55*self.synchronous(u).mean(1).repeat(1,4)*r
        pred=t*m+(1.-t)*local
        w=self.edges(h0[:,0])
        l,s=self.spectral(h0[:,0])
        roi=lambda z:z.detach().index_select(-1,self.core)
        spread=(roi(v)-roi(m)[:,None]).square().mean(1)
        powr=((s.square()*l.detach().exp())@self.spatial)*g.square()
        logits=self.probe(torch.cat([h0.mean(1).detach(),roi(pred),roi(pred).abs(),spread,roi(m),
                                      roi(local),roi(powr.log1p())],1))
        scores=self.progress(h[:,0].detach().mean(1))
        q=torch.cat([logits,m,v.flatten(1),w,l,g.clamp_min(1.e-7)],1)
        return pred,q,a,scores,t,local

    def forward(self,x):
        pred,q,a,scores,_,_=self.decode_all(x)
        if self.training:
            q=torch.cat([q,scores,a.flatten(1)],1)
        return pred,q

    def variants(self,x):
        p,q,a,s,t,l=self.decode_all(x)
        return {"base":q[:,9:169],"earlier":a[:,0],"pilot":a[:,1],"local":l}


def objective(p,y,q,net):
    core=net.core
    e=q[:,1356:].reshape(len(p),-1,160)-y[:,None]
    loss=A.objective(p,y,q[:,:1354],net)
    cost=e.index_select(-1,core).square().mean(-1)+.17*e.square().mean(-1)
    aux=cost[:,:-1]
    prob=torch.cat([(cost[:,:1]>cost[:,-1:]).to(cost),
                    (cost[:,:1]>cost[:,1:2]).to(cost)],1)
    l=nn.functional.binary_cross_entropy_with_logits(q[:,1354:1356],prob)
    if net.style=="Mild":
        return loss+.15*aux.mean()+.03*l
    if net.style=="Sharp":
        return loss+.8*aux.mean()+.03*l
    if net.style=="Norm":
        return loss+.6*(aux+.001).sqrt().mean()+.03*l
    if net.style=="Pair":
        return loss+.22*aux.mean()+.09*A.Z.relative(e[:,0],y,net)[:,1:].mean()+.03*l
    return loss+.38*aux.mean()+.03*l


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Response(name,mode,w,d,data),objective
