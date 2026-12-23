"""When can exterior measurements validate an inward transfer?

Fit competing conditional predictions of *entire sides*. Score them with
and without access to the opposite face or transverse neighbors. Learn
a common inward map from the resulting signed residuals. All covariances
are estimated on the fitting partition. A row and every other reading
on its side are absent from the references that predict it.
"""
import torch
import numpy as np
from torch import nn
from ..h15 import operator,reader
from ..h15.source import rms,norm
from ..h17 import ascent
from . import arrival


def faces(plan):
    x,y=(plan[:,:2]-9.5).T
    groups=np.where(abs(x)>abs(y),x>0,2+(y>0))
    if len(np.unique(groups))!=4:raise ValueError("sides")
    return groups


def signature(plan,x):
    # A trace shape is used in fitting only. No labels for solver,
    # geometry family or target type enter its definition.
    u,v=plan[:,0],plan[:,1]
    t=plan[:,2]
    space=abs(u[:,None]-u)+abs(v[:,None]-v)
    dt=t[:,None]-t
    def delta(p):
        i,j=np.where(p)
        return rms(x[:,i]-x[:,j]).log()
    rate=delta((space==0)&(dt==1))
    slow=delta((space==0)&(dt>=3))
    tangent=delta((space==1)&(dt==0))
    across=delta((space>=11)&(dt==0))
    return torch.cat([rate,slow-rate,tangent,across],1)


def cells(x):
    groups=[torch.arange(len(x),device=x.device)]
    for i in (0,2,1):
        groups=[h for g in groups for h in g[x[g,i].argsort(stable=True)].tensor_split(2)]
    return groups


@torch.no_grad()
def moments(plan,fit):
    # Balanced source subsampling ahead of the unsupervised partition.
    n=min(65536,min(len(x)for x,y in fit))
    z=torch.cat([norm(x[torch.linspace(0,len(x)-1,n,device=x.device).long()])[0]for x,y in fit])
    blocks=cells(signature(plan,z))
    g=z.T@z/len(z)
    out=[]
    for ix in blocks:
        b=z[ix]
        out.append(.93*(b.T@b/max(1,len(b)))+.07*g)
    return torch.stack(out).cpu().double()


def cross(plan,cov):
    # Universal kriging on every face. A nuisance DC level is fitted on
    # the allowed subset. With no other faces leave the comparison out.
    label=faces(plan)
    masks=[]
    for tag in ("away","lateral","across"):
        current=[]
        for side in range(4):
            src=(label!=side)
            if tag=="lateral":src&=(label!=(side^1))
            if tag=="across":src&=(label==(side^1))
            dst=label==side
            current.append((np.flatnonzero(src),np.flatnonzero(dst)))
        masks.append(current)
    g=cov+torch.eye(75,dtype=cov.dtype)*.002
    weights=torch.zeros(len(g),3,75,75,dtype=g.dtype)
    for i,group in enumerate(masks):
        for a,b in group:
            m=g[:,a[:,None],a]
            k=g[:,a[:,None],b]
            v=torch.linalg.solve(m,torch.cat([k,torch.ones_like(k[:,:,:1])],2))
            c=v[:,:,:-1]
            z=v[:,:,-1:]
            c=c+(1.-c.sum(1,keepdim=True))*z/z.sum(1,keepdim=True)
            weights[:,i,a[:,None],b]=c
    residual=torch.eye(75,dtype=g.dtype)-weights
    variance=((g[:,None]@residual)*residual).sum(2)
    return residual,variance


def operators(plan,fit,rule):
    c=moments(plan,fit)
    if rule=="Pooled":c=c.mean(0,keepdim=True).expand_as(c)
    w,v=cross(plan,c)
    # We evaluate signed errors at the held-out points, not whitened
    # residuals for a single randomly chosen point.
    return dict(whold=w.permute(2,0,1,3).flatten(1).float(),
                precision=v.clamp_min(.001).reciprocal().float())

class Bridge(arrival.Arrival):
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,"Joint" if kind=="Speed"else "Fixed",data,h,k)
        self.method=kind
        plan=reader.geometry(name)
        operator.register(self,operators(plan,data["fit"],kind))
        self.enc=nn.Linear(6*self.s+12+8,h)
        self.correct=nn.Sequential(nn.Linear(5*8+12,80),nn.SiLU(),nn.Linear(80,8*2+6))
        self.correct[-1].weight.data.mul_(.1)
        self.correct[-1].bias.data.zero_()

    def audit(self,z):
        e=(z@self.whold).view(len(z),8,3,75)
        # All three competitions have exactly the same held targets.
        r=e.square()
        err=(r*self.precision).mean(-1)
        rho=(r.mean(-1)+.0001).log()
        ll=(err+.0001).log()-self.precision.log().mean(-1)
        before=rho[:,:,1:]-rho[:,:,:1]
        cond=torch.cat([ll,before],2)
        return e,cond

    def encode(self,z):
        b=len(z)
        residual,s=ascent.P.groups((z@self.filter).view(b,4,-1))
        rate=rms(z@self.rate)
        fast=rms(z[:,:8]-z[:,8:16])
        a=torch.cat((s,rate,fast),1)
        power=torch.cat((a,.25*a.log()),1)
        move=self.redirect(power).view(b,3,4).tanh()*.36
        ext,f,r,g=residual.unbind(1)
        trace=torch.stack([z,.67*(f-r)+.4*ext,.53*(g+f+r)+.32*ext],1)
        trace=trace+move@residual
        e,features=self.audit(z)
        if self.action=="blind" or self.method=="Blind":features=features*0.
        v=self.correct(torch.cat([power,.3*features.flatten(1)],1))
        # This is a tempered predictive score, not a likelihood of
        # independent errors. Overlap of reference sets is substantial.
        w=v[:,:8]-.86*features[:,:,0]
        if self.method=="Reverse" or self.action=="reverse_score":w=-w
        if self.method=="Even" or self.action=="even":w=0.*w
        fit=w.softmax(-1)
        cross=(fit[:,None]@e.flatten(2)).view(b,3,75)
        all_,lateral,opposite=cross.unbind(1)
        surprise=torch.stack([all_,lateral-all_,opposite-all_],1)
        polar,scale=ascent.P.groups(surprise)
        gates=v[:,16:].reshape(b,2,3).tanh()
        direction=.48*polar[:,1:]+.31*gates@polar
        if self.method=="NoCross"or self.action=="no_cross":direction=0.*direction
        u=torch.cat([trace,direction],1)
        u=(u@self.mat).view(b,5,self.g,self.s).transpose(1,2).flatten(2)
        p=torch.cat([power,.55*fit+.1*v[:,8:16]],-1)
        h=self.enc(torch.cat([u,self.mask.expand(b,-1,-1),p[:,None].expand(-1,self.g,-1)],-1))
        for layer in self.layers:h=layer(h)
        return h,(rate+.002).pow(.73)[:,None]
