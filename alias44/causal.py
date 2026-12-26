"""Test propagation on held-out exterior innovations before inferring inside.

Twelve time-zero values within the 67 observations are hidden from
the dynamic proposal. Its only job is a causal extrapolation at the
exterior. The full response model can then use all its 75 reports.
"""
import torch
from torch import nn
import torch.nn.functional as F
from design43 import continuum as U,aperture as A
from . import witness as W


def times():
    _,p,_,_=A.layout()
    order=torch.argsort(torch.tensor(p[:,2]!=0,dtype=torch.int32),stable=True)
    p=p[order.numpy()]
    assert (p[:12,2]==0).all()and(p[12:,2]<0).all()
    ix={tuple(a):i-12 for i,a in enumerate(p) if a[2]<0}
    lag=[ix[u,v,-1]for u,v,_ in p[:12]]
    past=[i-12 for i,(u,v,w)in enumerate(p)if w==-1 and (u,v,-3)in ix]
    diff=[[ix[u,v,k]for u,v,t in p if t==-3]for k in (-1,-2,-3)]
    assert past and len(past)==16 and min(lag)>=0
    return order,torch.tensor(lag),torch.tensor(diff).flatten()


class Predict(nn.Module):
    def __init__(self):
        super().__init__()
        order,lag,diff=times()
        self.register_buffer("order",order)
        self.register_buffer("ref",lag)
        self.register_buffer("past",diff)
        self.probe=nn.Linear(103,3*160,bias=False)
        self.even=nn.Linear(103+4,160)
        self.trunk=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,240),nn.SiLU(),nn.Linear(240,184))
        self.act=nn.Linear(160,12,bias=False)
        self.pure=nn.Linear(48,12,bias=False)

    def forecast(self,history):
        # All indices, centerings, scales and heads exclude time zero.
        h=history-history[:,:1]
        z=h-h.mean(1,True)
        x=z/A.rms(z)
        a,b,c=z.index_select(1,self.past).chunk(3,1)
        d,e=a-b,b-c
        w=d-e
        u=A.rms(torch.cat([d,e],1))+.009*A.rms(z)
        y=torch.cat([d/u,e/u,w/(A.rms(w)+.002*u)],1)
        ratio=torch.cat([A.rms(f)for f in (d,e,w,d+e)],1)/A.rms(z)
        q=torch.cat([x,y],1)
        a,b,r=self.probe(q).chunk(3,1)
        v=self.even(torch.cat([q.abs(),(ratio+.001).log()],1))
        p,t,l=self.trunk(v+1.8*a.tanh()*b.tanh()).split([160,12,12],1)
        pred=self.act(p*r)+.33*self.pure(y)
        return pred,u,t.clamp(-5.,2.),l.clamp(-5.,2.)

    def observed(self,x):
        x=x.index_select(1,self.order)
        y=x[:,:12]-x[:,12:].index_select(1,self.ref)
        d,u,t,l=self.forecast(x[:,12:])
        return y/u,d,t,l

    def loss(self,x):
        y,d,t,l=self.observed(x)
        # A paired comparison with the best independent symmetric
        # zero-mean model under a Student likelihood with 3 d.f.
        def cost(y,t):return t+2.*torch.log1p((y*(-t).exp()).square()/3.)
        return (cost(y-d,t)+.45*cost(y,l)).mean()

    def features(self,x):
        y,d,t,l=self.observed(x)
        def logloss(y,t):return t+2.*torch.log1p((y*(-t).exp()).square()/3.)
        e,b=logloss(y-d,t),logloss(y,l)
        f=torch.cat([e,b,b-e,t,l,d.abs().log1p(),y.abs().log1p(),
                     (d*y)/(1.+d.square()+y.square())],1)
        return f,b-e


class Gate(W.Witness):
    def __init__(self):
        super().__init__()
        self.forecaster=Predict()
        self.head=nn.Sequential(nn.Linear(98,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))

    def odds(self,x):
        c=super().forward(x)
        v,r=self.forecaster.features(x)
        score=self.head(torch.cat([v.detach(),c,c.tanh()],1))+.5*c
        return c,score,r

    def loss(self,x,mode):
        other=self.negative(x,mode)
        c,v,_=self.odds(torch.cat([x,other]))
        def ce(t):
            a,b=t.chunk(2)
            return .5*(F.softplus(-a)+F.softplus(b)).mean()
        return ce(c)+ce(v)+.5*self.forecaster.loss(x)


class Reader(U.Reader):
    def __init__(self,bank,key="Probe",width=288,rank=320,fixed=None):
        super().__init__(bank,"NoLong",width,rank,fixed)
        self.kind=key
        self.witness=Gate()
        self.learn=.84

    def acceptance(self,x):
        c,v,r=self.witness.odds(x)
        gate=v.sigmoid()
        if self.kind=="Reference":gate=c.sigmoid()
        if self.kind=="ByOdds":gate=(v+1.45).sigmoid()
        if self.kind=="Coherent":gate=F.relu(2.*gate-1.)
        if self.kind=="Difference":gate=((r.sum(1,True)/4.)+.5).sigmoid()
        if self.kind=="Doubt":gate=torch.minimum(c.sigmoid(),gate)
        if self.kind=="Causal":gate=(v>0.).to(x)
        if self.kind=="ProbeFree":gate=torch.ones_like(gate)
        return gate

    def estimate(self,x,raw,j):
        y,views,r=super().estimate(x,raw,j)
        if self.training:return y,views,r
        z=self.acceptance(x)
        prob=(z*r[:,:1].sigmoid()).clamp(.00001,.99999)
        risk=torch.cat([torch.logit(prob),z*r[:,1:]],1)
        return y*z,views*z[:,None],risk

    def loss(self,x,picks):
        return super().loss(x,picks)+.021*self.witness.loss(x[:,:67],self.kind)
