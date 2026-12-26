"""Learn the evidence for a chronological, predictive exterior.

The conditional null consists of matched exterior snapshots drawn
separately at each past time. The endpoint is sign-symmetric under
that hypothesis. No extra training rows or target values enter the
likelihood-ratio estimate. At deployment this part uses the prefix.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from design43 import aperture as A,continuum as U
from . import order_check as O


def stencils():
    _,p,_,_=A.layout()
    ix={tuple(t):j for j,t in enumerate(p)}
    s=np.array([[ix[u,v,k]for u,v,t in p if t==-3]for k in (-3,-2,-1)])
    z=np.array([[ix[u,v,k]for u,v,t in p if t==0 and (u,v,-3)in ix]for k in (-3,-2,-1,0)])
    assert s.shape==(3,16)and z.shape==(4,8)
    return np.r_[s.ravel(),z.ravel()],-p[:,2].astype(int)


def contrasts(q,u):
    a,b,c=q.unbind(1)
    f,g=b-a,c-b
    def corr(x,y):return (x*y).mean(1,True)/(A.rms(x)*A.rms(y)+.000001*u*u)
    v=q-q.mean(2,True)
    j,k,l=v.unbind(1)
    r,s=k-j,l-k
    log=torch.cat([(A.rms(w)/u+.0003).log()for w in (j,k,l,f,g,g-f,g+f,r,s,s-r)],1)
    pair=torch.cat([corr(x,y)for x,y in ((j,k),(k,l),(j,l),(f,g),(r,s),(f,r),(g,s))],1)
    # Change in the spatial derivative of each ordered quartet.
    t=q.unflatten(-1,(-1,4))
    d=(t[...,1:]-t[...,:-1]).flatten(2)
    h,i,k=d.unbind(1)
    x,y=i-h,k-i
    wave=torch.cat((corr(h,i),corr(i,k),corr(x,y),corr(h,k),
                    (A.rms(x-y)/u+.001).log()),1)
    return torch.cat((log,pair,wave),1)


class Witness(nn.Module):
    def __init__(self):
        super().__init__()
        t,s=stencils()
        self.register_buffer("time",torch.as_tensor(s,dtype=torch.long))
        self.register_buffer("take",torch.as_tensor(t,dtype=torch.long))
        self.register_buffer("swap",torch.as_tensor(O.indices()[:67],dtype=torch.long))
        self.register_buffer("col",torch.arange(67))
        self.sign=nn.Linear(80,192,bias=False)
        self.logit=nn.Sequential(nn.Linear(96+66,160),nn.SiLU(),nn.Linear(160,128),nn.SiLU(),nn.Linear(128,1))

    def forward(self,x):
        q=x-x.mean(1,keepdim=True)
        z=q.index_select(1,self.take)/A.rms(q)
        w=torch.ones_like(z[:,:1])
        a=z[:,:48].reshape(-1,3,16)
        b=z[:,48:].reshape(-1,4,8)
        v=torch.cat([contrasts(p,w)for p in (a,b[:,:3],b[:,1:])],1)
        y,r=self.sign(z).chunk(2,1)
        return self.logit(torch.cat([v,y.tanh()*r.tanh()],1))

    def negative(self,x,mode):
        n=len(x)
        idx=torch.arange(n,device=x.device)[:,None]
        # Donors close in three observable nuisance summaries. No
        # family identifier, simulator parameters or outcomes.
        mu=x.mean(1,True)
        std=A.rms(x-mu)
        delta=A.rms(x[:,:8]-x[:,8:16])
        z=torch.cat([.22*std.log(),.9*torch.asinh(mu/std),(.08+delta/std).log()],1)
        d=(z.square().sum(1,True)+z.square().sum(1,True).T-2.*z@z.T)
        penalty=(idx==idx.T).float()*1.e6
        jitter=torch.rand_like(d)
        # About one fifth of draws are from the whole batch.
        mask=(idx%5==0)if mode!="Unmatched"else idx>=0
        near=torch.where(mask,torch.zeros_like(d),d)+penalty+jitter*.23
        choices=near.topk(4,largest=False).indices
        addr=torch.cat([idx,choices],1).index_select(1,self.time)
        data=x[addr,self.col[None]]
        norm=(x-mu)/std
        scaled=mu+std*norm[addr,self.col[None]]
        alt=torch.where(idx%2==0,data,scaled)
        if mode=="Unscaled":alt=data
        if mode=="SwapOnly":alt=x.index_select(1,self.swap)
        return alt

    def loss(self,x,mode):
        other=self.negative(x,mode)
        a,b=self(torch.cat([x,other],0)).chunk(2)
        return .5*(F.softplus(-a)+F.softplus(b)).mean()


class Reader(U.Reader):
    def __init__(self,bank,key="Witness",width=288,rank=320,fixed=None):
        super().__init__(bank,"NoLong",width,rank,fixed)
        self.kind=key
        self.witness=Witness()
        self.learn=.84

    def estimate(self,x,raw,j):
        y,views,r=super().estimate(x,raw,j)
        if self.training:return y,views,r
        score=self.witness(x)
        if self.kind=="Odds":score=score+1.65
        if self.kind=="Strict":score=score-1.65
        p=score.sigmoid()
        z=p if self.kind!="Threshold"else (p>.5).float()
        # Under the paired null no directed prediction can improve
        # expectation over zero. Report a conservative directional
        # success estimate conditional on coherence.
        if self.kind=="Stop":z=F.relu(2.*p-1.)
        prob=(p*r[:,:1].sigmoid()).clamp(.00001,.99999)
        risk=torch.cat([torch.logit(prob),p*r[:,1:]],1)
        return y*z,views*z[:,None],risk

    def loss(self,x,picks):
        return super().loss(x,picks)+.030*self.witness.loss(x[:,:67],self.kind)
