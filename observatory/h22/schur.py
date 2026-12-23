"""Resolve weak single-trace signals using crossed excitation/material changes.

Fit Walsh components of the full normal equations. The four maps use a
shared inverse. At inference only one cell is ever passed to this module.
Nonlinear routing uses per-trace evidence. Test identities in tests_schur.
"""
import torch
from torch import nn
from . import movement as D,projected
from ..h15 import operator
from ..h15.source import norm,rms
from ..h17 import propagation as P

def equations(z,u,shuffle=False):
    if z.ndim!=2 or u.ndim!=2 or len(z)!=len(u) or len(z)%4:raise ValueError("crossed")
    if shuffle:
        # Change block membership without affecting any paired input/target.
        idx=torch.arange(len(z),device=z.device).reshape(4,-1).T.flatten()
        z=z[idx]
        u=u[idx]
    a,b=projected.walsh(z),projected.walsh(u)
    gram=a.transpose(0,1).transpose(1,2)@a.transpose(0,1)/len(z)
    cross=a.transpose(0,1).transpose(1,2)@b.transpose(0,1)/len(z)
    return gram,cross

def resolved(gram,cross,ridge):
    n=gram.shape[-1]
    pooled=gram.sum(0)
    eye=torch.eye(n,device=gram.device,dtype=gram.dtype)
    reg=pooled+ridge*eye
    # The residual from ridge shrinkage belongs to no known intervention.
    out=torch.linalg.solve(reg,torch.cat((gram,cross),2))
    return out,torch.linalg.inv(reg)

def maps(fit,shuffle=False,ridge=.024):
    iset=[]
    prec=[]
    denom=[]
    for x,y in fit:
        z,s=norm(x.double())
        u=y[:,:16].double()/s
        # One physical observable in standardized trace units, per trace.
        # Normalize by a shared fold-specific energy for the feature channels.
        unit=rms(u).mean().clamp_min(.000001)
        gram,cross=equations(z,u/unit,shuffle)
        q,v=resolved(gram,cross,ridge)
        iset.append(q)
        prec.append(v)
        denom.append(unit)
    return torch.stack(iset).float(),torch.stack(prec).float(),torch.stack(denom).float()

def evaluate(z,m,n):
    return (z@m).reshape(len(z),n,4,91)

OPTIONS=("Resolve","FalseBlocks","Marginal","NoTargets","NoReturn","NoMotion","NoRouting",
         "Pilot","ResolveRate","Chronos","Residual","NoFilter","Duo")

class Resolve(D.Movement):
    def __init__(self,mode,fit,kind="Resolve",h=112,k=24,depth=3,crossed=None):
        if kind not in OPTIONS:raise ValueError(kind)
        super().__init__(mode,fit,"Direct",h,k,depth)
        self.variant=kind
        self.n=4
        crossed=fit[-4:] if crossed is None else crossed
        if len(crossed)!=self.n:raise ValueError("paired bank")
        m,v,e=maps(crossed,kind=="FalseBlocks")
        if kind=="Marginal":
            m=m.sum(1,keepdim=True).expand_as(m)*.25
        operator.register(self,dict(transform=m.permute(2,0,1,3).reshape(75,-1),
                  precision=v.transpose(0,1).reshape(75,-1),units=e))
        self.route=nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,4*4))
        self.route[-1].weight.data.mul_(.14)
        self.route[-1].bias.data.zero_()
        self.entry=nn.Linear(6*self.s+4*16+32,h)
        self.change=nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,4*12))
        self.change[-1].weight.data.mul_(.28)
        self.change[-1].bias.data.zero_()
        del self.mix
        if kind!="ResolveRate":del self.adjust
        self.register_buffer("inv",self.output.argsort(1))
    def tracks(self,z):
        n=len(z)
        f=evaluate(z,self.transform,self.n)
        prior=(z@self.precision).view(n,self.n,75)
        d=(prior*z[:,None]).mean(2).clamp_min(.00001)
        extracted=f[:,:,:,:75]
        fronts=f[:,:,:,75:]
        a=D.split(z,self.splitter)
        sizes=rms(a)
        delta=rms(z@self.rate)
        pilot=rms(z[:,:8]-z[:,8:16])
        allc,w=P.groups((z@self.filter).reshape(n,4,75))
        if self.variant=="NoFilter":allc=allc*0.
        info=torch.cat((sizes[...,0],delta,pilot,w),1)
        info=torch.cat((info,.22*torch.log(info+.00001)),1)
        strength=rms(fronts.sum(2)).squeeze(-1)
        high=rms(extracted[:,:,3]).squeeze(-1)
        if self.variant=="NoTargets":strength=strength*0.+1.
        summary=torch.cat((info,.27*torch.log(d),.27*torch.log(strength+.00005),
                     .27*torch.log(high+.00005)),1)
        logits=self.route(summary).view(n,4,4)-.48*torch.log(d)[:,:,None]
        if self.variant=="NoRouting":logits=logits*0.
        # Convex fusion across simulation sources, separately per component.
        law=logits.softmax(1)
        out=(law[:,:,:,None]*f).sum(1)
        hidden=out[:,:,75:]
        v=hidden/(.11+rms(hidden))
        signals=out[:,:,:75]
        x=signals/(.023+rms(signals))
        if self.variant=="NoReturn":x=x*0.
        if self.variant=="NoTargets":v=v*0.
        return x,v,summary,a/(sizes+.000025),allc,law
    def encode(self,z):
        n=len(z)
        x,v,info,observed,allc,law=self.tracks(z)
        d,p=info[:,4:5],info[:,5:6]
        profile,rough,drift,bend=observed.unbind(1)
        ext,f,r,t=allc.unbind(1)
        base=torch.stack([z,rough,drift+.31*ext,bend+.30*(f-r)],1)
        if self.variant=="NoMotion":base=torch.stack([z,x[:,1],x[:,2],x[:,3]],1)
        if self.variant in ("Chronos","Duo"):
            base=torch.stack([z,(f-r)*.67+ext*.4,(t+f+r)*.53+ext*.32,drift],1)
        if self.variant in ("Resolve","NoTargets","FalseBlocks","Marginal","NoRouting","Residual",
                "ResolveRate","Pilot","Duo","NoFilter"):base=base+.38*x
        M=self.change(info).view(n,4,12).tanh()
        innovations=base+.43*M@torch.cat((observed,allc,x),1)
        if self.action=="isolate":innovations=base
        if self.action=="remove_joint":v=v.clone();v[:,3]=0.
        movement=drift+.48*bend
        if self.variant=="NoMotion":movement=x[:,0]
        y=(torch.cat((innovations,movement[:,None]),1)@self.mat).view(n,5,self.g,self.s)
        signals=y.transpose(1,2).flatten(2)
        q=v[:,None].expand(-1,self.g,-1,-1).gather(3,self.inv[None,:,None].expand(n,-1,4,-1))
        signed=q.flatten(2)*self.sign[None,:,None]
        u=torch.cat((signals,self.mask.expand(n,-1,-1),signed,info[:,None].expand(-1,self.g,-1)),2)
        h=self.entry(u)
        for layer in self.layers:h=layer(h)
        gain=(d+.002).pow(.73)
        if self.variant=="Pilot":gain=(p+.000012).pow(.92)
        if self.variant=="ResolveRate":
            r=(p+.000004).pow(.72)*(d+.000004).pow(.28)
            gain=r*torch.exp(1.48*(torch.sigmoid(self.adjust(info[:,:20]))-.5))
        if self.variant=="Residual":gain=(d+.000012).pow(.875)
        return h,gain[:,None]

def objective(m,z,y,n,weight=.36):
    p,_,f=m.decode(*m.encode(z),n)
    v=y[:,:16]
    risk=operator.objective
    if m.variant in ("Pilot","ResolveRate","Residual","Chronos","Duo"):
        rate=rms(z[:,:8]-z[:,8:16])
        def risk(a,b):
            r=rate[-len(b):]
            if b.ndim>2:r=r[:,None]
            u=.16*torch.sqrt((r+.00001).clamp(.00002,.8))+.15*r
            return (rms(a-b)/(u+rms(b))).mean()
    loss=risk(p,v)
    if n:
        a=f.view(n,5,100)
        t=y[-n:,16:516].reshape_as(a)
        loss=loss+.29*risk(a,t)+.0725*risk(a[:,2:]-a[:,1:-1],t[:,2:]-t[:,1:-1])
    return loss
