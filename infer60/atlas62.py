"""One H53 reconstruction with cross-validated, scale-specific spatial updates."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from reach53.gradient import Gradient,instruments,trust
from reach53.origin import target,rms,Origin,solve
from reach53.frames import risk,objective_pair,dct
from reach53.frontier import centered
from reach53.operator import dense
from .innovation import Check,ATTRS,power,SPECS

PRIMARY="Witness"
ARMS=(PRIMARY,"WithoutCheck","Independent","OneScale","OnlyBase","OnlyLaw",
      "NoRegret","NoSign","NoTrend","NoSplit","ExactH53","Recenter")
BANDS=3
RAW=9
EXTRA=8


def cos(u,v):
    return ((u*v).mean(-1,True)/(rms(u)*rms(v))).clamp(-1.,1.)


def projectors():
    q=dct().astype("d")
    # radial frequency strata include entire two-dimensional eigenspaces
    order=sorted([(i*i+j*j,i,j) for i in range(4)for j in range(4)])
    f=np.array([k[0]for k in order])
    a=np.stack([q[:,k]@q[:,k].T for k in (f==1,(f>=2)&(f<=5),f>5)])
    assert np.allclose(a.sum(0),np.eye(16)-1./16.,atol=2.e-7)
    return torch.tensor(a,dtype=torch.float32)


def straight(v):
    """Signed ratio of candidate loss advantage to maximum displacement."""
    y,a,b=v
    x=rms(a-y)
    z=rms(b-y)
    d=rms(a-b)
    # Positive when switching from a to b reduces the exact norm loss.
    v=((a-b)*(a+b-2.*y)).mean(-1,True)/(x+z).clamp_min(1.e-8)
    return (v/d).clamp(-1.,1.),d


class Witness(nn.Module):
    def __init__(self,name=PRIMARY):
        super().__init__()
        assert name in ARMS
        self.name=name
        self.base=Gradient("Gradient")
        # Enable angular dependence on the radius in the internal channels.
        self.base.name="NoRadius" if name in ("NoSplit","ExactH53")else "OneSweep"
        self.law=Check()
        self.register_buffer("filter",projectors(),persistent=False)
        self.local=dense(ATTRS+RAW+EXTRA,64,48)
        self.vote=dense(96+RAW,64,2*BANDS)
        self.gate=dense(96+RAW+9*BANDS,128,5*BANDS+3)

    def path(self,p):
        dc,init,field,scale,unit,logits,u=Origin.path(self.base,p)
        plane,*metrics=instruments(p,self.base.banks)
        c,h=trust(metrics,"Gradient")
        anchor=plane*c+h*field
        v,attrs,noise,relative,innovation=self.law(p,frozen=self.name=="Independent")
        unit=unit.clamp_min(1.e-19)
        base=field/unit
        first=init/unit
        raw=anchor/unit
        v=centered(v)/unit[:,None]
        sigma=noise/unit[:,None]
        # Suppress every deleted-innovation score including its precision.
        if self.name=="WithoutCheck":
            attrs=torch.cat([attrs[:,:,:7],attrs[:,:,7:12]*0.,attrs[:,:,12:13],
                             attrs[:,:,13:15]*0.,attrs[:,:,15:-1],attrs[:,:,-1:]*0.],2)
            relative=relative*0.
        if self.name=="NoTrend":raw=base
        if self.name=="ExactH53":base=raw
        if self.name=="Recenter":base=.5*(base+first)
        p0=p[:,:27].reshape(len(p),3,9)
        s=p0.diff(dim=1)
        accel=rms(centered(s[:,1]-s[:,0]))/unit
        q=torch.cat([torch.cat(metrics,1).log1p(),(scale/unit).log(),accel.log1p(),
             (p[:,75:76]//6)/2.,(p[:,75:76]%6)/5.,p[:,76:77].log()*.25],1)
        # Do not skew the H53 representation to make it easy to correct.
        base=base.detach()
        first=first.detach()
        raw=raw.detach()
        cue=torch.cat([cos(v,base[:,None]),cos(v,raw[:,None]),cos(v,first[:,None]),
                  (rms(v)+1.e-6).log(),(sigma+1.e-6).log(),(rms(v)/(sigma+1.e-6)).log1p(),
                  (rms(v-base[:,None])+1.e-6).log(),(rms(v-raw[:,None])+1.e-6).log()],2)
        if self.name=="NoSign":cue=cue*0.
        data=torch.cat([attrs,q[:,None].expand(-1,v.size(1),-1),cue],2)
        z=self.local(data.clamp(-16.,16.))
        summary=torch.cat([z.mean(1),z.amax(1),q],1)
        vote=self.vote(torch.cat([z,summary[:,None,48:].expand(-1,v.size(1),-1)],2))
        score,gain=vote.chunk(2,2)
        w=(score+1.5*relative).softmax(1)
        amp=1.+gain.tanh()
        if self.name=="OneScale":
            w=w.mean(2,True).expand_as(w)
            amp=amp.mean(2,True).expand_as(amp)
        plans=torch.bmm((w*amp).transpose(1,2),v)
        def split(x):
            return torch.einsum("bd,kde->bke",x,self.filter)
        proposal=torch.einsum("bkd,kde->bke",plans,self.filter)
        a,b,h0=map(split,(base,first,raw))
        r=proposal.detach()
        spread=torch.bmm(w.transpose(1,2),sigma.square()+power(v))
        spread=(spread-power(torch.bmm(w.transpose(1,2),v))).clamp_min(1.e-12).sqrt()
        details=torch.cat([cos(a,b),cos(a,r),cos(r,h0),cos(a,h0),
                 (rms(r)+1.e-6).log(),(rms(a)+1.e-6).log(),(rms(b)+1.e-6).log(),
                 (rms(h0)+1.e-6).log(),spread.detach().log()],2).flatten(1)
        params=self.gate(torch.cat([summary,details],1).clamp(-18.,18.))
        votes=params[:,:4*BANDS].reshape(len(p),BANDS,4)
        damp=params[:,4*BANDS:5*BANDS].sigmoid()*1.65
        advantage=params[:,5*BANDS:].tanh()
        if self.name=="NoRegret":advantage=advantage*0.
        votes=votes+torch.cat([advantage[:,:1]*0.,advantage],1)[:,None]
        alpha=votes.softmax(2)
        options=torch.stack((a,proposal,h0,torch.zeros_like(a)),2)
        if self.name=="OneScale":
            alpha=alpha.mean(1,True)
            damp=damp.mean(1,True)
        mix=(options*alpha[:,:,:,None]).sum(2)*damp[:,:,None]
        result=mix.sum(1)
        if self.name=="OnlyBase":result=base
        if self.name=="OnlyLaw":result=proposal.sum(1)
        return dict(dc=dc,field=field,scale=scale,unit=unit,logits=logits,u=u,
             anchor=anchor,init=init,modal=proposal.sum(1),response=result,
             weight=w,plan=alpha,advantage=advantage,compatibility=relative,
             departure=rms(base-result),uncertainty=spread.mean(1),
             heldout=innovation.square().mean(2))

    def forward(self,p):
        q=self.path(p)
        return q["dc"]+q["unit"]*q["response"]

    def paired_loss(self,row):
        q=self.path(row[:,:77])
        y=row[:,77:]
        dc,unit=q["dc"],q["unit"]
        label,_=objective_pair(y,dc/unit,unit)
        def loss(f):
            _,p=objective_pair(y,dc/unit+f,unit)
            return .8*risk(centered(label),centered(p))+.2*risk(label,p)
        with torch.no_grad():
            prob,angle=target(y,q["scale"],self.base.r)
            observed=centered(y)/unit
            base=q["field"]/unit
            control=torch.stack([q["modal"],q["anchor"]/unit,torch.zeros_like(base)],1)
            v,d=straight((observed[:,None],base[:,None],control))
        calibration=((q["advantage"]-v.squeeze(2)).square()*d.squeeze(2).clamp(max=2.)).mean(1)
        nll=-(prob*q["logits"].log_softmax(-1)).sum(1)
        angular=((q["u"]-angle[:,None]).square().mean(2)*prob[:,1:]).sum(1)
        primary=.45*loss(q["init"]/unit)+.55*loss(q["field"]/unit)+.045*nll+.15*angular
        other=.7*loss(q["response"])+.3*loss(q["modal"])+.12*calibration
        return (.5*primary+.5*other).mean()


def make(name):
    return Witness(name)
