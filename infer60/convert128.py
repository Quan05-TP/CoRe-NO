"""Risk under uncertain transfer of an exterior propagation sign.

A common spatial fallback is fitted from four historical deletions. One
candidate for a hidden-state update and one learned history reader compete
on each spatial band, with selective abstention under distribution shift.
"""
from . import policy123 as old
from .design80 import ctr,rms
from torch import nn
import torch

A=old.A
S=old.S
R=old.R
K=old.N
EPS=1.e-7
ARMS=("Bound","NoDrift","Simple","Shared","Point","Residual","Direct",
      "NoTransfer","NoChange","NoWitness","OnlyState","OnlyReader")
OPTIONS=("Primary","Fixed","OnlyPrior","GateOff","Free","NoState","NoReader",
       "Reverse","State","Adapter","HalfReader","Quiet","Tied",
       "Small","Large","InvertPrior","NoStress","NoSign")
INFO=("transfer","fit","accepted","state_weight","direct_weight","gain","spread",
      "shift","coherence","guard","state_gain","read_gain","cross","drift")


def rate(z,a,b):return ((z-a)/(b-a)).clamp(0.,1.)


def blend(x,y,u):return x+(y-x)*u[...,None]


def mix(z,w):return (w[...,None]*z).sum(-2)


def inner(x,y):return (x*y).mean(-1)


def energy(x):return x.square().mean(-1)


def standard(x):return x/(energy(x)+EPS).sqrt()[...,None]


def angle(x,y):return inner(standard(x),standard(y))


def bound(u):return u/(.20+u.abs())


def meta(x,z,e):
    # All covariates are measured or computed prior to evaluating any fit.
    trust=x[:,1]
    held=x[:,6]
    smooth=x[:,16]
    rough=x[:,32]
    edge=rate(x[:,29],1.38,2.16)
    v=rate(x[:,0],.35,.95)
    overlap=rate(smooth,.08,.82)
    equal=rate(rough,-.28,.18)
    # The strongest proxy cell alone is a poor reason to change
    # an estimator. Shrink reliance on pooled errors under covariate drift.
    good=rate(.46-held,.0,.34)*rate(smooth,.72,.995)
    base=z[:,:,A]
    anchor=z[:,:,0]
    kernel=z[:,:,7]
    # Different model discrepancy regimes. Nearly tied, low-accuracy
    # histories do not determine the preferred current length scale.
    neutral=.50*(z[:,:,2]+z[:,:,6])
    smoothfit=blend(base,kernel,good[:,None])
    forced=(1.-trust)*rate(held,.43,.84)
    reliability=x[:,1]*rate(held,.81,.98)*rate(.17-rough,.08,.62)*v
    fair=blend(smoothfit,neutral,reliability[:,None])
    fallback=blend(fair,anchor,forced[:,None])
    # Quieter output at high impulsiveness, roughness and low evidence
    # of recoverable spatial power. Retain resolved low frequencies.
    zero=rate(held,.92,1.06)*edge*equal*(.14+.76*v)*(1.-overlap)
    space=fallback*(1.-zero[:,None,None])
    drift=(1.-trust)*rate(held,.29,.74)
    # The interval below is a *working* radius around source calibration.
    # A/B evidence, boundary residual and state coherence enter separately.
    rf=rate(e[:,0],.31,2.36)
    rp=rate(e[:,2],.35,2.44)
    rh=rate(e[:,1],.4,2.8)
    mismatch=(rf+rp+rh)/3.
    prior=e[:,7].clamp(0.,1.)
    interval=(.035+.39*drift+.18*(1.-e[:,3])+.25*mismatch).clamp(.02,.90)
    allow=rate(e[:,8]+prior,.000045,.02)
    return space,anchor,base,neutral,kernel,prior,interval,allow,drift,zero


def contrast(a,b):
    mag=(energy(a)+energy(b)+EPS).sqrt()
    return torch.stack((angle(a,b),bound(mag),bound((energy(a-b)+EPS).sqrt()),
        (energy(a)-energy(b))/(mag.square()+EPS)),-1)


def pack(f,e,band,x,checks):
    w,anchor,base,neutral,kernel,prior,r,allow,drift,zero=meta(x,f,checks)
    state=f[:,:,S]
    reader=f[:,:,R]
    t0=contrast(w,state)
    t1=contrast(w,reader)
    t2=contrast(state,reader)
    t3=contrast(kernel,anchor)
    t4=contrast(neutral,anchor)
    info=torch.stack((prior,r,allow,drift,zero),1)
    body=torch.cat((x,checks,info),1)
    # The last learned reader enters as one argument. No predictions
    # from other source fits are combined here.
    ext=e[:,:,[0,2,4,7,11],:9].mean(2)
    band_info=torch.cat((t0,t1,t2,t3,t4,band,ext),2)
    return w,state,reader,body,band_info


def layer(d,h,k):return nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,k))


class Policy(nn.Module):
    def __init__(self,opt="Bound"):
        super().__init__()
        self.opt=opt
        assert opt in ARMS
        self.trunk=layer(62,48,32)
        self.band=layer(36,48,32)
        self.head=layer(64,48,5)
        self.register_buffer("modes",torch.eye(3))

    def forward(self,parts,report=False):
        base,state,reader,h,b=parts
        prior,rad,valid,drift,zero=h[:,-5:].unbind(-1)
        n=len(h)
        emb=self.trunk(h)
        ctx=self.band(torch.cat((b,self.modes.expand(n,3,3)),2))
        z=self.head(torch.cat((emb[:,None].expand(-1,3,32),ctx),2))
        if self.opt=="Shared":z=z.mean(1,True).expand_as(z)
        scale,law,change,value,news=z.unbind(-1)
        # Train two conditional signs and a state amplitude under a compact
        # likelihood offset. Deny gain in an unidentified sign interval.
        prior=prior[:,None]
        rad=rad[:,None]
        valid=valid[:,None]
        drift=drift[:,None]
        if self.opt=="NoDrift":rad=0.*rad
        if self.opt=="Simple":
            rad=rad*0.
            prior=.5+prior*0.
            valid=1.+valid*0.
        if self.opt=="Direct":base=reader+0.*base
        if self.opt=="NoWitness":prior=prior*0.+.36
        if self.opt=="NoTransfer":valid=valid*0.
        if self.opt=="NoChange":reader=base+reader*0.
        factor=.38+.62*torch.maximum(valid,1.-drift)
        # Keep a positive floor of trust for the protected spatial anchor.
        gain=1.+.41*scale.tanh()*factor
        stem=base*gain[...,None]
        direction=state-stem
        alternate=reader-stem
        score=(law+torch.logit(.998*prior+.001)).sigmoid()
        reliability=(change-1.2).sigmoid()
        sign=value.tanh()
        psi=news.tanh()
        cut=rad*(1.-.45*prior)
        driver=valid*score
        # Margin predicts a bounded directional value relative to the stem.
        # Keep it separate from a piecewise derivative of the action.
        credible=rate(sign-cut,-.15,.43)
        strong=rate(psi-(.06+.20*drift),-.12,.54)
        amount=driver*(.23+.77*credible)
        second=(.07+.26*strong)*reliability*(1.-.44*drift)
        if self.opt=="Point":amount,second=driver,.38*reliability
        if self.opt=="Residual":
            amount,second=driver*(.5+.5*sign),.35*reliability*(.5+.5*psi)
        if self.opt=="OnlyState":second=second*0.
        if self.opt=="OnlyReader":amount=amount*0.
        if self.opt=="NoChange":second=second*0.
        amount=amount.clamp(0.,1.)
        sec=second*(1.-amount)
        y=stem+amount[...,None]*direction+sec[...,None]*alternate
        pred=ctr(y.sum(1))
        if not report:return pred
        return pred,(base,state,reader,stem,amount,sec,driver,second,sign,psi,gain,strong,credible)


def target_sign(x,truth,scale,stem):
    d=(x-stem).detach()*scale[:,None,None]
    z=truth[:,None]-stem.detach()*scale[:,None,None]
    # Smooth bounded witness of a reduction in squared conditional error.
    den=(energy(d)+.036*energy(z)+.0003)
    return (inner(d,2.*z-d)/den).tanh()


def loss(model,row):
    *parts,y,s=row
    pred,view=model(parts,True)
    base,state,reader,stem,amount,sec,driver,second,sign,psi,gain,*_=view
    main=torch.linalg.vector_norm(pred*s[:,None]-y,dim=-1)/4.
    target=target_sign(state,y,s,stem)
    news=target_sign(reader,y,s,stem)
    # Control the signed update jointly with the final Euclidean error.
    cost=((target-sign).square()+(news-psi).square()).mean(1)
    regular=.003*(gain-1.).square().mean(1)
    return (main+.035*cost+regular).mean()


def variants(model,parts):
    y,z=model(parts,True)
    base,state,reader,stem,a,c,free,second,sign,psi,gain,strong,credible=z
    s,r=state-stem,reader-stem
    def out(v):return ctr(v.sum(1))
    def choose(t,u):return out(stem+s*t[...,None]+r*u[...,None])
    old0=parts[3][:,-5:-4]
    pred=torch.stack((y,choose(old0,0.*c),out(base),out(stem),choose(free,c*(1.-free)),
        choose(0.*a,second),choose(a,0.*c),choose(-a,c),out(state),
        out(reader),out(.5*(reader+stem)),out(0.*base),choose(a.mean(1,True),c.mean(1,True)),
        choose(.5*a,.5*c),choose(1.18*a,1.18*c),choose(1.-old0,0.*c),
        choose(free,second*(1.-free)),choose(free,0.*c)),1)
    gap=parts[3][:,-2]
    support=parts[3][:,-3]
    w=torch.stack((sign.mean(1),old0[:,0],support,a.mean(1),c.mean(1),gain.mean(1),
                 parts[3][:,-4],gap,psi.mean(1),credible.mean(1),
                 rms(out(s*a[...,None])),rms(out(r*c[...,None])),
                 angle(out(s),out(r)),gap),1)
    return pred,w
