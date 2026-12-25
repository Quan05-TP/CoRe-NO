"""Conditional exterior prediction, followed by a response decision.

Score the most recent frame under alternative latent transport laws.
Integrate out level and scale in the joint and prefix likelihoods.
The difference tests temporal extrapolation using the same 75 sensors.
"""
import numpy as np
import torch
from torch import nn
from . import physics as K
from transport28 import ambiguity as A, robust as H
from continuum25 import intake as I
from functools import lru_cache


def to_buffer(rows):
    def mat(j):
        v=np.stack([q[j] for q in rows])
        if v.ndim>1:v=v.transpose(1,0,2).reshape(v.shape[1],-1)
        return torch.from_numpy(np.ascontiguousarray(v))
    return tuple(mat(j)for j in range(1,6))


@lru_cache(1)
def static(mode):
    # CPU dictionary only. Each comparison has its own copy on the GPU.
    g=list(K.decompose(mode,[np.eye(91)]*3))[12:]
    cuts=tuple(sum(int(a[0][0]==k)for a in g) for k in ("pulse","roll","periodic","random"))
    assert cuts==(1120,1440,360,21)
    h=np.array([v[0][4]for v in g[:cuts[0]]],float)
    return to_buffer(g),torch.from_numpy(h)


def study(mode,data):
    r=K.study(data,I.CORE)
    ind=np.flatnonzero(K.geometry(mode)[:75,2]<0)
    vals=[]
    for label,xx,xy in K.components(mode,r):
        if len(vals)==12:break
        p,l=K.contrast(xx,0.)
        v,h=K.contrast(xx[ind[:,None],ind],0.)
        vals.append((label,p,l,v,h,p@xy))
    return to_buffer(vals)


def kernel(a,z,parts):
    p,d,r,h,f=parts
    def score(u,c,d):
        n=u.shape[1]-1
        w=(u@c).view(len(u),-1,n+1)
        return -.5*(d+n*((w*u[:,None]).sum(2)/n).clamp_min(1.e-22).log())
    e=score(a,p,d)
    past=score(z,r,h)
    mu=(a@f).view(len(a),-1,16)
    return e,past,mu


def stack(v):
    return torch.stack(v,1)


def mean(a,weights):
    return (a*weights.unsqueeze(2)).sum(1)


class Selection(nn.Module):
    def __init__(self,mode,data=None):
        super().__init__()
        self.mode=mode
        self.style="Regular"
        self.cuts=(12,1120,1440,360,21)
        (parts,speeds),train=static(mode),study(mode,data)
        self.register_buffer("speeds",speeds,persistent=False)
        self.register_buffer("older",torch.as_tensor(np.flatnonzero(K.geometry(mode)[:75,2]<0)))
        self.register_buffer("D",torch.tensor(K.graph(mode)[1].T,dtype=torch.double))
        for i in range(5):
            self.register_buffer("det"+str(i),parts[i],persistent=False)
            self.register_buffer("fit"+str(i),train[i])
        for k,b in zip(("basis","owner"),A.represent()):
            self.register_buffer(k,b)
        self.local=H.OnEdges(mode)

    def evidence(self,x):
        q=x.double()
        obs=q-q.mean(1,keepdim=True)
        step=obs@self.D
        size=obs.square().mean(1,keepdim=True).sqrt().clamp_min(1.e-20)
        rate=step.square().mean(1,keepdim=True).sqrt()
        dt=rate/size
        z=obs/size
        past=z.index_select(1,self.older)
        def fit(k):return tuple(getattr(self,k+str(i))for i in range(5))
        pairs=[kernel(z,past,fit(k))for k in ("fit","det")]
        e,h,res=(torch.cat(u,1)for u in zip(*pairs))
        test=e-h
        eta=.46
        logavg=lambda a:torch.cat([torch.logsumexp(eta*r,1,keepdim=True)-np.log(r.shape[1])
                                    for r in a.split(self.cuts,1)],1)
        total=logavg(e)
        update=total-logavg(h)
        post=tuple(torch.softmax(eta*r,1)for r in e.split(self.cuts,1))
        alt=tuple(torch.softmax(.32*r,1)for r in (e+.6*test).split(self.cuts,1))
        def propose(w):
            return [mean(m,a)*size for m,a in zip(res.split(self.cuts,1),w)]
        u,shot,roll,wave,_=propose(post)
        u1,bent,broad,wave1,_=propose(alt)
        pars=post[1]@self.speeds
        smooth,theta,cred=self.local(q)
        return (u,shot,roll,wave,u1,bent,broad,wave1,pars,total,update,
                smooth,theta,cred,rate,dt)

    def forward(self,x,p):
        return self.combine(self.evidence(x),p)

    def combine(self,context,p):
        (u,shot,roll,wave,u1,bent,broad,wave1,pars,total,update,
         smooth,theta,cred,rate,dt)=context
        # Conditional stability across hypotheses. Use a chronological
        # corroboration test instead of random sensor interpolation.
        test_score=total+.38*update
        if self.style=="NoTest":test_score=total
        train,pulse,thermal,per,null=test_score.split(1,1)
        sig=torch.sigmoid
        top=lambda *scores:torch.cat(scores,1).max(1,keepdim=True).values
        bounded=A.bounded
        def admit(a,other):
            return sig((a-other-2.5)/1.9)
        prob=admit(pulse,top(train,thermal,per,null))*sig((dt-.43)/.115)
        exact=sig((per-top(train,thermal,null,pulse)-6.5)/1.55)
        large=admit(thermal,top(train,pulse,per,null))
        rapid=sig((train-top(null,thermal,pulse,per)+1.)/1.95)
        natural=sig((dt-.17)/.048)
        drift=large*sig((.105-dt)/.028)
        strength=sig((cred-33.)/6.)*sig((theta[:,3:4]-1.4)/.43)
        stable=(1.-natural)*strength
        p=p.double()
        slow=bounded(smooth,rate*1.15)
        y=bounded(p,rate*2.)
        xfer=bounded(shot,rate*2.3)
        moving=bounded(roll,rate*1.32)
        if self.style=="NoPulse":prob=prob*0.
        if self.style=="NoWave":exact=exact*0.
        if self.style=="NoRoll":
            drift=stable=drift*0.
            slow=slow*0.
        if self.style=="NoStudy":
            rapid=rapid*0.
        coherent=(1.-exact)*prob
        remainder=(1.-exact)*(1.-prob)
        wind=remainder*(drift+(1.-drift)*stable)
        b=remainder*(1.-drift)*(1.-stable)*rapid
        unresolved=(1.-exact-coherent-wind-b).clamp_min(0.)
        if self.style=="NoPrior":
            b=torch.ones_like(b)
            exact=coherent=wind=unresolved=b*0.
        wave=bounded(wave,rate*3.3)
        secondary=bounded(wave1,rate*3.3)
        if self.style in ("NoLearn","NoEmpirical"):
            # Nuisance linear predictor or no fitted response, respectively.
            y=bounded(u,rate*2.) if self.style=="NoLearn" else p*0.
            p=y
        if self.style=="NoStudy":
            p=y=y*0.
        # Arm labels used only in specified ablation runs.
        base=b*y+exact*wave+coherent*xfer+wind*(drift*moving+(1.-drift)*slow)
        extra=b*y*.93+exact*secondary+coherent*bounded(bent,rate*2.3)
        extra+=wind*(drift*bounded(broad,rate*1.15)+(1.-drift)*slow*.84)
        if self.style=="Mean":extra=base
        if self.style=="Hard":
            weights=torch.cat((b,coherent,wind,exact,unresolved),1)
            choice=torch.nn.functional.one_hot(weights.argmax(1),5).to(weights)
            base=extra=mean(stack((y,xfer,moving,wave,y*0.)),choice)
        if self.style=="RawOnly":
            base=extra=p
        answer,rat=A.action(base,extra,self.basis,self.owner)
        mass=torch.cat((b,exact+coherent,wind,unresolved),1)
        info=torch.cat((train-null,pulse-null,thermal-null,per-null,
                        pars[:,None],prob,drift,dt,mass,rate,cred,stable,rat.mean(1,keepdim=True)),1)
        notes=torch.cat((p,base,extra,slow,info),1)
        return answer,notes
