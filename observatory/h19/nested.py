"""A nested response anchored at the actual first-stage measurement budget.

The initial field and the change due to the rest of the trace share the
same space-time decoder. The first estimate can access only 16 scalars.
Evaluate the energy and signed influence of the revision in fixed bands.
"""
import torch
from torch import nn
from ..h15 import reader,operator,coherence,innovation
from ..h15.source import norm,rms
from . import arrival,changes


def split(fit):
    # Intercept-preserving regression. Target coordinates and hidden
    # response values cannot enter the fit of the conditional sampler.
    c=innovation.products(fit).cpu()
    a=c[:16,:16]+torch.eye(16,dtype=c.dtype)*.004
    b=c[:16,16:]
    x=torch.linalg.solve(a,torch.cat([b,torch.ones_like(b[:,:1])],1))
    m,v=x[:,:-1],x[:,-1:]
    m=m+v*(1.-m.sum(0))/v.sum(0)
    return torch.cat((torch.eye(16,dtype=c.dtype),m),1).float()


def meter():
    q=changes.coefficients()
    # A single core projection at all five temporal offsets.
    z=torch.zeros(100,3)
    z[:6,0]=1.
    z[6:28,1]=1.
    z[28:,2]=1.
    return q,z

def compare(p0,p1,y,q,mask):
    # Utility is measured in units of predicted movement. Cauchy-Schwarz
    # gives |score| <= 1 when the exact movement RMS is used. The floor
    # makes values continuous when a revision vanishes.
    x=torch.stack((y-p0,y-p1,p1-p0),2)
    def diff(w):
        return (w[:,:,0]-w[:,:,1])/(.008+w[:,:,2])
    u=(((x@q).square()@mask)/mask.sum(0)).clamp_min(1.e-16).sqrt()
    v=rms(x.view(*x.shape[:3],10,10)[...,3:7,3:7].flatten(3))
    return diff(torch.cat([u,v],-1))


class Nested(arrival.Arrival):
    """The pilot branch never observes even a scale statistic of the tail."""
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,"Fixed"if kind!="Variable"else"Joint",data,h,k)
        self.form=kind
        proj=split(data["fit"])
        q,m=meter()
        operator.register(self,dict(initial=proj,qproj=q,grouping=m))
        self.entry=nn.Linear(3*self.s+4,96)
        self.coarse=nn.Sequential(coherence.Pool(96,True),coherence.Pool(96,True),nn.Linear(96,h))
        self.coarse[-1].weight.data.mul_(.5)
        self.coarse[-1].bias.data.zero_()
        self.gate=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,64),nn.SiLU(),nn.Linear(64,20))
        self.gate[-1].weight.data.mul_(.15)
        self.gate[-1].bias.data.zero_()
        self.correlate=nn.Linear(self.s,h,bias=False)
        self.correlate.weight.data.mul_(.16)

    def first(self,z):
        a=z[:,:16]
        pilot,sd=norm(a)
        fill=pilot@self.initial
        fill=fill-fill.mean(1,keepdim=True)
        dif=pilot[:,:8]-pilot[:,8:16]
        v=rms(dif)
        power=torch.cat([v,.25*v.log(),rms(fill),rms(pilot[:,:8])],1)
        diff=torch.cat([dif,-dif],1)@self.initial
        u=(torch.stack([fill,diff/(.02+v)],1)@self.mat).view(len(z),2,self.g,self.s)
        x=torch.cat([u.transpose(1,2).flatten(2),self.mask.expand(len(z),-1,-1),
                     power[:,None].expand(-1,self.g,-1)],-1)
        return self.coarse(self.entry(x)),((v+.002).pow(.73)*sd)[:,None],fill*sd

    def encode(self,z):
        h,s=super().encode(z)
        low,s0,est=self.first(z)
        v=(z-est)/(rms(z-est)+.01)
        a=(v@self.mat).view(len(z),self.g,self.s)
        if self.form=="Blind" or self.action=="blind":a=0.*a
        h=h+self.correlate(a)
        # A signed value head predicts actual movement efficiency in 3
        # spatial frequency bands and the core. No pilot target at test.
        b=low.detach()
        if self.form=="Plain":b=0.*b
        u=self.gate((h-.5*b).mean(1)).view(-1,5,4).tanh()
        if self.form=="Anchor":h=h+.42*b
        return (low,s0,h,u),s

    def merge(self,a,b,v):
        x=(b-a).view(len(a),5,100)
        level=.36+.88*(v[:,:,:3]*7.+.8).sigmoid()
        if self.form=="Reverse" or self.action=="reverse_value":
            level=.36+.88*(-v[:,:,:3]*7.+.8).sigmoid()
        if self.form=="Open" or self.action=="open":level=level*0.+1.
        if self.form=="Core" or self.action=="core":
            level=.36+.88*(v[:,:,3:]*7.+.8).sigmoid().expand_as(level)
        t=((x@self.qproj)*(level@self.grouping.T))@self.qproj.T
        return a+t.flatten(1)

    def stages(self,state,s):
        low,s0,h,u=state
        n=len(h)
        _,a0,f0=super().decode(low,s0,n)
        _,a1,f1=super().decode(h,s,n)
        y=self.merge(f0.detach(),f1,u.detach())
        if self.action=="first":y=f0
        if self.action=="second":y=f1
        if self.action=="subtract":y=f0-(y-f0)
        p=y[:,self.central]
        t=a1+(p[:,None]-a1.mean(1,keepdim=True))
        return y,p,t,f0,f1,u

    def decode(self,state,s,count=0):
        y,p,parts,_,_,_=self.stages(state,s)
        return p,parts,y[-count:] if count else None

    def learning(self,z,y,count):
        all_,p,parts,a,b,u=self.stages(*self.encode(z))
        low=a[:,self.central]
        a,b=[w[-count:].view(count,5,100)for w in (a,b)]
        ref=y[-count:,16:516].view(count,5,100)
        v=compare(a.detach(),b.detach(),ref,self.qproj,self.grouping)
        loss=(u[-count:]-v).square().mean()
        start=operator.objective(low,y[:,:16])+.33*operator.objective(a,ref)
        return all_,.35*start+.26*loss
