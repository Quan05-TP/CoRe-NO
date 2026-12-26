"""Intervene on time dependence while keeping each spatial snapshot intact.

Use a zero response for the null or pair opposite future increments
of equal size. Under a symmetric norm zero minimizes the paired loss.
Detection and prediction use only the 75 measurements at deployment.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from design43 import aperture as A,continuum as U,designs as D
from design43 import choice as X


def moments():
    _,p,_,_=A.layout()
    look={tuple(v):i for i,v in enumerate(p)}
    pos=[(x,y) for x,y,t in p if t==0 and (x,y,-3)in look]
    past=[[look[x,y,t]for x,y in pos] for t in (-3,-2,-1,0)]
    assert len(pos)==8
    return torch.as_tensor(past,dtype=torch.long)


def evidence(x,indices):
    # Leave the most recent report out of a constant or linear
    # extrapolation. Compare errors with a spatial bottleneck scale.
    a,b,c,d=x.index_select(1,indices.flatten()).chunk(4,1)
    z=x-x.mean(1,keepdim=True)
    w=A.rms(z)
    f,g,h=b-a,c-b,d-c
    parts=(f,g,h,g-f,h-g,h-2*g+f,d-a,
           d-d.mean(1,keepdim=True),c-c.mean(1,keepdim=True))
    size=torch.cat([A.rms(r)for r in parts],1)
    log=(size/w+.001).log()
    def product(u,v):
        return (u*v).mean(1,keepdim=True)/(A.rms(u)*A.rms(v)+.000001*w*w)
    center=lambda t:t-t.mean(1,keepdim=True)
    z=torch.cat([product(u,v)for u,v in ((f,g),(g,h),(f,h),(h-g,g-f),
                 (center(a),center(b)),(center(b),center(c)),(center(c),center(d)))],1)
    return torch.cat([log,z],1)


class Reader(U.Reader):
    def __init__(self,bank,key="Exchange",width=288,rank=320,fixed=None):
        super().__init__(bank,"NoLong",width,rank,fixed)
        self.kind=key
        self.register_buffer("past",moments())
        _,p,c,_=A.layout()
        self.register_buffer("lags",torch.as_tensor(
            -np.concatenate([p,c])[:,2],dtype=torch.long))
        self.register_buffer("site",torch.arange(355))
        self.classifier=nn.Sequential(nn.Linear(width+16,96),nn.SiLU(),nn.Linear(96,1))
        self.count=16 if key!="Quarter"else 32
        self.learn=.84

    def exchange(self,x):
        # Access only the current source draw. Every real observation
        # from a given time comes from a single donor. Match scale and
        # tracking offsets without consulting target values.
        n=len(x)
        data=x[:,:355]
        past=data[:,:67]
        mu=past.mean(1,keepdim=True)
        norm=A.rms(past-mu)
        unit=(data-mu)/norm
        shifts=torch.randint(1,n,(1,4),device=x.device)
        shifts=F.pad(shifts,(1,0))
        i=torch.arange(n,device=x.device)[:,None]
        rows=(i+shifts[:,self.lags])%n
        shuffled=unit[rows,self.site[None]]
        broken=torch.cat([mu+norm*shuffled,x[:,355:]],1)
        # The last examples are excluded from paired policy labels.
        mask=(i>=n-self.count)
        return torch.where(mask,broken,x),mask

    def read(self,x,raw,j):
        data,extra=self.sensor.complete(x,raw,j)
        y,views,h=self.channel(data,extra,D.frames(j))
        stats=evidence(x,self.past)
        if self.kind=="Hidden":stats=stats*0.
        latent=h.detach()if self.kind!="Joint"else h
        conf=self.classifier(torch.cat([.47*latent,stats],-1))
        gate=conf.sigmoid()
        if self.kind=="Penalty":gate=gate*0.+1.
        if self.kind=="Guard":gate=1.-(1.-gate).square()
        return y*gate,views*gate[:,None],self.risk(h.detach()),conf,y,views

    def estimate(self,x,raw,j):return self.read(x,raw,j)[:3]

    def loss(self,x,picks):
        x,is_null=self.exchange(x)
        n=len(x)
        m=n//self.paired
        cond=x[:,:67]
        u=self.sensor.enc(cond)
        h,f=self.policy(u)
        allv=self.sensor.reports(x)
        legs=torch.arange(n,device=x.device)
        a=(f[:,0].detach()>0.).long()
        first=torch.cat([self.sensor.arms.expand(m,4).flatten()//2,a[m:]])
        ix=torch.cat([legs[:m,None].expand(-1,4).flatten(),legs[m:]])
        q=cond.index_select(0,ix)
        v=allv[ix,2*first,:4]
        signals=tuple(b.index_select(0,ix)if b is not None else None for b in u)
        second=self.policy.next(h.index_select(0,ix),q,first,v,signals).flatten()
        best=2*first[4*m:]+second.detach()[4*m:].lt(0.).long()
        toss=torch.rand(n-m,device=x.device)
        explore=torch.randint(0,4,(n-m,),device=x.device)
        rest=torch.where(toss<self.learn,best,explore)
        j=torch.cat([self.sensor.arms.expand(m,4).flatten(),rest])
        if self.key_fixed():j=j*0+self.fixed
        pred,views,r,conf,plain,allplain=self.read(q,allv[ix,j],j)
        broken=is_null.index_select(0,ix)
        no=broken.float()
        classification=F.binary_cross_entropy_with_logits(conf,1.-no)
        if self.kind=="Detect":
            pred,views=plain,allplain

        target=x[:,355:].index_select(0,ix)
        unit=signals[2]
        objective=D.end_error
        active=~broken
        label=torch.where(broken,torch.zeros_like(target),target)
        err=objective(pred,label,unit)
        aux=objective(views,label[:,None],unit[:,None]).mean(1)
        if self.kind=="Symmetric":
            def symmetric(y,t,u):return .5*(objective(y,t,u)+objective(y,-t,u))
            err=torch.where(broken,symmetric(pred,target,unit),err)
            aux=torch.where(broken,symmetric(views,target[:,None],unit[:,None]).mean(1),aux)
        if self.kind=="Detect":
            err=err*active
            aux=aux*active
        assert err.shape==aux.shape==(len(ix),1)
        def avg(t):
            return (.25*t[:4*m].sum()+t[4*m:].sum())/n
        base=avg(err+.054*aux)
        # What is recoverable? Heads see only the response network
        # state, and are trained on actual improvement over zero.
        quality=X.accuracy(D.end_error(pred.detach(),target,unit),pred.detach(),target,unit)
        quality=quality*active.float()
        cal=avg(F.binary_cross_entropy_with_logits(r[:,:1],quality[:,:1],reduction="none")+
                F.smooth_l1_loss(r[:,1:],quality[:,1:],beta=.10,reduction="none"))
        g=second[:4*m].reshape(m,2,2)[:,:,0]
        actual=err[:4*m].detach().reshape(m,4)
        paths=actual.view(m,2,2)
        chosen=paths.gather(2,(g.detach()<0.).long()[...,None]).squeeze(2)
        d=chosen[:,0]-chosen[:,1]
        # Square loss on differences estimates conditional mean,
        # not conditional median. Clip extreme tail influence only.
        def risk(p,y):
            return (p-y.clamp(-.75,.75)).square().mean()
        value=(risk(f[:m,0],d)+risk(f[:m,1:],actual-actual.mean(1,keepdim=True))
               +risk(g,paths[...,1]-paths[...,0]))
        if self.key_fixed():value=0.*value
        return base+.026*cal+2.4*value+.059*classification
