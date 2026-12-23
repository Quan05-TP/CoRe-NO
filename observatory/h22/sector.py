"""Learn which degrees of a propagator the external observations should share.

For each observed trace distribute the same oriented state over orthogonal
channels. The conditional geometry comes from the exterior alone. A
directional response produced on one trace is updated most by training
examples with a similar inferred distribution. No true test type is used.
"""
import torch
import numpy as np
from torch import nn
from ..h15 import operator,orbit,coherence
from ..h15.source import norm,rms
from ..h17 import ascent,propagation as P
from . import bank as B,movement as D,beacon

def likelihood(fit,ridge=.028):
    mean=[]
    spread=[]
    for x,y in fit:
        z,_=norm(x.double())
        power=rms(z[:,:8]-z[:,8:16])
        spread.append((power+.00004).log().std().clamp_min(.37))
        mean.append((z.T@z/len(z),(power+.00004).log().mean()))
    cov,mu=map(torch.stack,zip(*mean))
    A=cov+ridge*torch.eye(75,device=cov.device)
    logdet=torch.linalg.slogdet(A)[1]
    return dict(prec=torch.linalg.inv(A).transpose(0,1).reshape(75,-1).float(),
                det=logdet.float(),rate_mu=mu.float(),rate_std=torch.stack(spread).float())

def likelihood_score(z,m):
    scale=rms(z[:,:8]-z[:,8:16])
    u=(z@m.prec).reshape(len(z),-1,75)
    size=((u*z[:,None]).sum(2)/74.).clamp_min(.00001)
    evidence=-.5*(m.det+74.*size.log())
    error=((scale+.00004).log()-m.rate_mu)/m.rate_std
    rate=-.5*error.square()
    return evidence,rate

def action(plan):
    mat,out,sgn=coherence.legs(plan,8)
    p=torch.tensor([1.,1.,-1.,-1.])
    # Four signed views and eight standard scalar views of EXACTLY the
    # same trace. Zero entries encode missing locations, never extra data.
    return (torch.cat((mat,mat[:4]*p[:,None,None])),
            torch.cat((P.mapping(8),P.mapping(4))),torch.cat((sgn,p)))

def split_channel(logits,minimum=0.):
    q=logits.softmax(-1)
    return torch.sqrt(q*(1.-minimum)+minimum/q.shape[-1])

def lifted(h,sector):
    n,g,d=h.shape
    return (h.reshape(n,g,sector.shape[1],-1)*sector[:,None,:,None]).reshape(n,g,d)

RULES=("Sector","OnePrior","BareSector","NoSector","Independent","Wall","Mirror",
       "FastRate","NoPrior","EqualShare","Partitioned","Mixture","ClockShare","SharedScale",
       "NoMotionSector","ScaleSector","Observed","Isotropic")

class Model(ascent.Flow):
    def __init__(self,mode,fit,kind="Sector",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        plan,g=D.makeplan(mode)
        super().__init__(plan,fit,8,"Free",h,k)
        self.variant=kind
        self.action=None
        mat,order,sign=action(plan)
        self.g=12
        self.mat=mat.flatten(0,1).T.contiguous()
        self.mask=mat.abs().sum(2)
        self.order=order
        self.sign=sign
        self.h=h
        del self.redirect,self.enc,self.output
        self.nlaws=len(fit)
        operator.register(self,dict(**likelihood(fit),
           motion=torch.as_tensor(np.concatenate(D.projections(plan),1),dtype=torch.float32)))
        self.layers=self.layers[:depth]
        n=20+2*self.nlaws
        self.encoder=nn.Linear(5*self.s+n,h)
        self.learn=nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,4*8+2))
        self.learn[-1].weight.data.mul_(.2)
        self.learn[-1].bias.data.zero_()
        self.decision=nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,1+4+4))
        # Interacting sharing patterns before and after the nonlinear layers.
        self.use_clock=kind in ("ClockShare","SharedScale")
        if self.use_clock:
            del self.map
            self.path=beacon.Phases(plan,8,h,"Registered",k*2)
        self.action=None

    def summarize(self,z):
        e,r=likelihood_score(z,self)
        e=(e-e.amax(1,keepdim=True)).clamp_min(-64.)*.08
        r=(r-r.amax(1,keepdim=True)).clamp_min(-16.)*.21
        m=D.split(z,self.motion)
        p=rms(m)
        rate=rms(z@self.rate)
        fast=rms(z[:,:8]-z[:,8:16])
        c,w=P.groups((z@self.filter).reshape(len(z),4,75))
        s=torch.cat((p.squeeze(2),rate,fast,w),1)
        if self.variant =="NoPrior":e=e*0.;r=r*0.
        if self.variant=="OnePrior":e=e*0.
        info=torch.cat((s,.22*(s+.00001).log(),e,r),1)
        return info,m/(p+.000025),c

    def routing(self,info):
        logits=self.decision(info)
        if self.variant=="Partitioned":
            # Categorical specialization, trained through a temperature.
            logits=logits*4.
        p=logits[:,:1].sigmoid()
        a=split_channel(logits[:,1:5],.01)
        b=split_channel(logits[:,5:9],.01)
        if self.variant=="Independent":b=a
        if self.variant=="Wall"or self.action=="wall":p=p*0.+1.
        if self.variant=="Mirror"or self.action=="mirror":p=p*0.
        if self.variant=="EqualShare"or self.action=="equal":p=p*0.+.5
        if self.variant=="Isotropic":p=p*0.+.5
        if self.variant in ("BareSector","NoSector","Isotropic")or self.action=="nosector":
            a=a*0.+.5;b=b*0.+.5
        if self.variant=="Mixture"or self.action=="late":a=a*0.+.5
        if self.variant=="Observed"or self.action=="early":b=b*0.+.5
        return p,a,b

    def coordinates(self,z):
        n=len(z)
        info,m,c=self.summarize(z)
        x=self.learn(info)
        profile,rough,drift,bend=m.unbind(1)
        ext,f,r,t=c.unbind(1)
        # Distinguish signs of the temporal predictor from static contrast.
        a=torch.stack([z,.64*(f-r)+.4*ext,.47*(t+f+r)+.31*ext,drift+.28*bend],1)
        if self.variant in ("FastRate","ScaleSector"):
            a=torch.stack([z,rough,drift+.31*ext,bend+.30*(f-r)],1)
        if self.variant=="NoMotionSector":
            a=torch.stack([z,.67*(f-r)+.4*ext,.53*(t+f+r)+.32*ext,ext],1)
            m=m*0.
        mix=x[:,2:].view(n,4,8).tanh()*.35
        a=a+mix@torch.cat((m,c),1)
        s=(a@self.mat).reshape(n,4,self.g,self.s).transpose(1,2).flatten(2)
        t=torch.cat((s,self.mask.expand(n,-1,-1),info[:,None].expand(-1,self.g,-1)),2)
        v,w=info[:,4:5],info[:,5:6]
        rate=(v+.002).pow(.73)
        if self.variant!="BareSector":
            pilot=(w+.000008).pow(.84)*(v+.000008).pow(.16)
            rate=torch.exp(.73*x[:,:1].tanh()+
                    torch.lerp(rate.log(),pilot.log(),x[:,1:2].sigmoid()))
        if self.variant=="SharedScale":rate=(v+.002).pow(.73)
        return self.encoder(t),info,rate

    def code(self,z):
        x,info,rate=self.coordinates(z)
        p,a,b=self.routing(info)
        h=lifted(x,2.*a)
        for layer in self.layers:
            # No group sees another group's hidden states.
            h=torch.cat((layer(h[:,:8]),layer(h[:,8:])),1)
        v=lifted(h,2.*b)
        return v,rate,p,a,b

    def read(self,z):
        h,rate,p,a,b=self.code(z)
        if self.use_clock:
            ref=self.path.acquire(z)
            joint=torch.cat((ref,ref[:,:4]*self.sign[None,8:,None,None]),1)
            raw=self.path.amplitudes(h,joint).flatten(2)@self.path.dictionary()
        else:raw=self.map.coefficients(h)
        f=raw.gather(2,self.order.expand(len(z),-1,-1))*self.sign[None,:,None]
        left=f[:,:8].mean(1)
        right=f[:,8:].mean(1)
        return (left+p*(right-left))*rate

    def field(self,z):return self.read(z)
    def forward(self,z):
        return self.read(z)[:,self.central]

def objective(m,z,y,n,weight=.36):
    v=m.read(z)
    obj=operator.objective
    if m.variant not in ("BareSector","SharedScale"):
        speed=rms(z[:,:8]-z[:,8:16])
        def obj(a,b):
            r=speed[-len(a):]
            if b.ndim==3:r=r[:,None]
            div=.22*torch.sqrt((r+.000004).clamp(.00003,.9))+.10*r
            return (rms(a-b)/(div+rms(b))).mean()
    loss=obj(v[:,m.central],y[:,:16])
    if n:
        a=v[-n:].view(n,5,100)
        t=y[-n:,16:516].reshape_as(a)
        loss=loss+.29*obj(a,t)+.0725*obj(a[:,2:]-a[:,1:-1],t[:,2:]-t[:,1:-1])
    return loss
