"""Estimate a decision boundary with the loss actually reported in testing.

For prediction a and signed increment y, the sign of the gain along ra
depends only on w=<a,y>/<a,a>. A positive r helps iff r < 2w.
Retain the orthogonal energy t=||y-wa||/||a||. Conditional on the
available trace the expected gain is a one-dimensional concave function
of r determined entirely by the law of (w,t). Train a discretized
distribution of the two coordinates, without giving them to the reader.
"""
import numpy as np
import torch
from torch import nn
from . import stream as S,gauge
from ..h15.source import rms

def axes():
    proj=torch.tensor([-25.,-8.,-4.,-2.,-1.,-.5,-.2,0.,.10,.25,.375,.5,
                       .625,.75,1.,1.25,1.5,2.,3.,4.,6.,10.,25.])
    perp=torch.tensor([0.,.1,.25,.5,.75,1.,1.5,2.,3.,5.,8.,15.,25.,50.])
    return proj,perp

def target(a,y):
    den=(a*a).mean(1,keepdim=True).clamp_min(1.e-16)
    w=(a*y).mean(1,keepdim=True)/den
    return w,rms(y-w*a)/den.sqrt()

def dist(v,j):
    u=v.clamp(j[0],j[-1])
    i=(u>j[None]).sum(1,keepdim=True).clamp(min=1,max=len(j)-1)
    qa=1.-(u-j[i-1])/(j[i]-j[i-1])
    b=torch.zeros((len(v),len(j)),device=v.device,dtype=v.dtype)
    return b.scatter(1,i-1,qa).scatter(1,i,1.-qa)

def posterior_labels(a,y,proj,perp):
    w,t=target(a,y)
    return (dist(w,proj)[:,:,None]*dist(t,perp)[:,None]).flatten(1)

def table(w,t,r):
    x=w[:,None,None]
    z=t[None,:,None]
    norm=(x*x+z*z).sqrt()
    eps=(norm+((x-r)**2+z*z).sqrt()).clamp_min(1.e-12)
    # Exact improvement in units of ||a||. Reverse triangle bounds it by |r|.
    gain=(r*(2*x-r))/eps
    win=(2*x>r).expand_as(gain)
    return gain.flatten(0,1),win.flatten(0,1).float()

class Decision(nn.Module):
    def __init__(self,inp):
        super().__init__()
        w,t=axes()
        r=torch.arange(0,2.01,.125)
        g,b=table(w,t,r)
        for name,item in (("w",w),("t",t),("r",r),("gain",g),("wins",b)):
            self.register_buffer(name,item)
        self.trunk=nn.Sequential(nn.LayerNorm(inp),nn.Linear(inp,96),nn.SiLU(),
                                 nn.Linear(96,64),nn.SiLU())
        self.dist=nn.Linear(64,len(w)*len(t))
        self.naive=nn.Linear(64,2)
    def forward(self,features):
        h=self.trunk(features)
        return self.dist(h),self.naive(h)
    def loss(self,a,y,features):
        logits,raw=self(features.detach())
        label=posterior_labels(a.detach(),y,self.w,self.t)
        ce=-(label*torch.log_softmax(logits,dim=1)).sum(1)
        util=(rms(y)-rms(y-a.detach()))/rms(a.detach())
        event=(util>0).float()
        mse=(raw[:,:1]-util).square()
        bce=nn.functional.binary_cross_entropy_with_logits(raw[:,1:],event,reduction="none")
        return ce+.5*(mse+bce).flatten()
    def actions(self,features):
        logits,raw=self(features)
        p=logits.softmax(1)
        v=p@self.gain
        win=p@self.wins
        k=v.argmax(1)
        return dict(opt=self.r[k],utility=v[:,8],probability=win[:,8],direct=raw[:,0],
                    event=raw[:,1].sigmoid(),opt_value=v.amax(1),values=v,probs=win)

class Estimate(gauge.Joint):
    def __init__(self,kind,g=12,h=144,k=24):
        super().__init__(kind,g,h,k)
        self.bound=Decision(2*h+17)

    def statistics(self,x,mask):
        h,p,amp=self.encode(x,mask)
        pred=self.map(h).gather(2,self.dst.expand(len(x),-1,-1))*self.sign[None,:,None]
        a,b=pred[:,:8].mean(1),pred[:,8:].mean(1)
        y=a+p*(b-a)
        err=pred-y[:,None]
        raw=[p,rms(a),rms(b),rms(y),rms(b-a),rms(err[:,:8].flatten(1)),
             rms(err[:,8:].flatten(1)),rms(y-y.mean(1,keepdim=True))]
        z=torch.cat(raw,1)
        cos=(a*b).mean(1,keepdim=True)/(rms(a)*rms(b))
        f=torch.cat([h[:,:8].mean(1),h[:,8:].mean(1),z,.2*z.clamp_min(1.e-7).log(),cos],1)
        return y*amp,f

def learn(model,w,m):
    x,y=w[:,:S.N],w[:,S.N:]
    a,f=model.statistics(x,m)
    sy=rms(y).flatten()
    z=torch.where(m,x,0.)
    xm=z.sum(1)/S.BUDGET
    sd=(z.square().sum(1)/S.BUDGET-xm.square()).clamp_min(1.e-16).sqrt()
    primary=rms(a-y).flatten()/(sy+.25*sd)
    return primary+.02*model.bound.loss(a,y,f)
