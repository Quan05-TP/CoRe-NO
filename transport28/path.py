"""Predict the effect of extra, measured channels in a signed physical frame."""
import torch
from torch import nn
from . import correct as B
from .affine import A, O, M, C


class Chain(B.Filter):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        self.variant=name
        # The zero-time pilot is always known. Predict the remaining
        # zero-time channels from *all* previous times and this pilot.
        if name!="FullFrame":
            self.recent=self.recent[:,8:].clone()
            self.previous=self.previous[:,8:].clone()
            self.past[:8]=torch.arange(8)
        else:
            self.past=self.past.clone()
        self.n=self.recent.shape[1]
        del self.change,self.initial,self.gate,self.reading
        self.motion=nn.Linear(384,self.n)
        self.lift=nn.Linear(self.n,384,bias=False)
        self.revise=C.Unit(384)
        self.advance=nn.Sequential(nn.Linear(384,384),nn.SiLU(),nn.Linear(384,384))
        self.jump=nn.Linear(384,160,bias=False)
        self.est=A.F.Transport({"NoPhase":"NoPhase","NoBand":"NoBand","Reverse":"Inverse",
                                  "Opposed":"Alternate"}.get(name,"Flow"))
        self.register_buffer("factor",torch.tensor([0.,.58,.58,.58,.58]).repeat_interleave(32))
        if name=="Stronger":
            self.factor*=1.6
        if name=="Original":
            self.factor*=0.
        self.frame=name

    def update(self,w,d):
        z=d@self.chart.T
        y=self.est.apply_edges(w,z)
        return d+(nn.functional.pad(y,(32,0))*self.factor)@self.chart

    def filter(self,x):
        u,r=self.evidence(x)
        views,amp,h=self.extract(u)
        f=1.-2.*O.centered(u)[1][:,None]*self.flip
        g=(amp*r).clamp_min(1.e-6)
        take=lambda j:x.index_select(1,j.flatten()).view(-1,4,self.n)
        current=40.*(take(self.recent)-take(self.previous))/g[:,None]*f
        expected=self.motion(h)
        diff=current-expected
        z=h+self.lift(diff)
        mean=views*r[:,None]
        if self.frame=="Layer":
            delta=self.out(self.revise(z))-self.out(self.revise(h))
        elif self.frame=="Independent":
            delta=self.jump(self.advance(z)-self.advance(h))
        else:
            delta=self.out(z)-self.out(h)
        edge=self.est(h.view(-1,h.size(-1)))
        update=self.update(edge,delta.reshape(-1,160)).view(-1,4,160)
        dv=torch.gather(update,2,self.restore[None].expand(len(x),-1,-1))*g[:,None]*f
        posterior=mean+dv
        m=posterior.mean(1)
        t=self.bridge(x)
        units,rate=self.standard(x)
        local=.55*self.synchronous(units).mean(1).repeat(1,4)*rate
        p=t*m+(1.-t)*local
        a=self.edges(z[:,0])
        log,scale=self.spectral(z[:,0])
        roi=lambda v:v.detach().index_select(-1,self.core)
        spread=(roi(posterior)-roi(m)[:,None]).square().mean(1)
        power=((scale.square()*log.detach().exp())@self.spatial)*g.square()
        logits=self.probe(torch.cat([z.mean(1).detach(),roi(p),roi(p).abs(),spread,roi(m),
                                       roi(local),roi(power.log1p())],1))
        q=torch.cat([logits,m,posterior.flatten(1),a,log,g],1)
        return p,q,expected-current,mean.mean(1),t,local


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Chain(name,mode,w,d,data),B.objective
