"""Direct response risk and learned identifiability from source systems.

One extra readout at a time, identical architecture for every competitor.
No identity, source index, time stamp, internal measurement or other
contemporaneous query is an input to the deployed policy.
"""
import torch
from torch import nn
from . import evidence122 as e
from .design80 import ctr,rms

N=e.N
A=N-4
S=N-3
R=N-2
W=48
D=16
EXPS=("Decision","Pure","Attenuate","Global","NoState","NoExterior","Evidence","Late","Tilt")
TRIAL=("Full","NoState","Static","Cold","NoReader","OnlyReader","Correction","SharedGate","Ungated")
STEPS=(32,128,384,832)


def join(record,readout):
    fields,expert=e.join(record,readout)
    # Keep normalized fields finite, restoring physical units only outside.
    data=(fields,expert,record["band"],record["cond"],record["checks"])
    return tuple(x.flatten(0,1).float().clamp(-6.,6.) for x in data)


def priors(fields,expert,cond,checks):
    # Posterior trust inferred only from *exterior* replay gaps.
    risk=expert[...,0]
    trust=cond[:,1]
    cert=checks[:,7]
    quiet=1.-cond[:,16]
    quality=((cond[:,6]-.69)/.33).clamp(0.,1.)
    shift=(1.-trust)*quality
    # Candidate-specific confidence evidence on a log scale.
    z=-3.4*(risk-risk[:,:,:e.K].amin(-1,True)).clamp(0.,3.)
    hist=1.-.87*shift
    bias=z.new_tensor([1.,-.75,-.1,-1.,.45,-.7,-.8,.28,-.15,-.15,-.28,-.35,-.35,
                       1.2,.2,.2,-.7])
    z=z*hist[:,None,None]+bias
    z[:,:,0]+=shift[:,None]*2.7
    z[:,:,7]+=(.65*cond[:,16]-.35)[:,None]
    z[:,:,A]-=shift[:,None]*1.7
    z[:,:,-1]+=((quality-.66)*2.+quiet*.7)[:,None]
    z[:,:,R]+=shift[:,None]*.45
    return z,cert


def mix(weights,fields):
    return ctr((fields*weights[...,None]).sum(-2).sum(-2))


def head(d,n):return nn.Sequential(nn.Linear(d,W),nn.SiLU(),nn.Linear(W,n))


class Policy(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        assert name in EXPS
        self.body=head(45+12,W)
        self.scale=head(4+3+W,D)
        self.candidate=head(16+N,2*D)
        self.confidence=head(2*D+4,3)
        self.offset=head(W+4,N)
        self.register_buffer("ids",torch.eye(N))
        self.register_buffer("bands",torch.eye(3))

    def forward(self,parts,report=False):
        f,e0,band,cond,checks=parts
        name=self.name
        n=len(cond)
        if name=="NoState":
            f=f.clone()
            f[:,:,S]=f[:,:,A]
            e0=e0.clone()
            e0[:,:,S]=e0[:,:,A]
            checks=checks*0.
        if name=="NoExterior":
            e0=e0.clone()
            e0[...,:9]=0.
            cond=cond.clone()
            cond[:,1:9]=0.
            cond[:,20:23]=0.
            cond[:,34:]=0.
            band=band.clone()
            band[...,3]=0.
        prior,cert=priors(f,e0,cond,checks)
        h=self.body(torch.cat((cond,checks),-1))
        hl=h[:,None].expand(n,3,W)
        u=self.scale(torch.cat((hl,band,self.bands.expand(n,3,3)),-1))
        k,j=self.candidate(torch.cat((e0,self.ids.expand(n,3,N,N)),-1)).chunk(2,-1)
        bilinear=(k*u[:,:,None]).sum(-1)/D**.5
        local=self.offset(torch.cat((hl,band),-1))
        logit=local+bilinear
        if name=="Global":logit=logit.mean(1,True).expand_as(logit)
        if name=="Pure":prior=prior*0.
        if name=="Attenuate":logit=logit*0.
        z=prior+logit
        z=z.clone()
        z[:,:,S]=-100.
        a=z.softmax(-1)
        v=(j*a[...,None]).sum(2)
        alpha,excess,margin=self.confidence(torch.cat((u,v,band),-1)).unbind(-1)
        # Baseline, candidate contrast and signed gain each live in the
        # identical three orthogonal subspaces for every neural arm.
        base=(a[...,None]*f).sum(2)
        if name=="Pure":cert=.5+0.*cert
        c=(cert*.998+.001)[:,None]
        rel=logit[:,:,S]-(a*logit).sum(-1)+alpha
        gate=(torch.logit(c)+rel).sigmoid()
        gain=1.+.65*excess.tanh()
        if name=="Evidence":gate=c.expand_as(gate)
        if name=="NoState":gate=0.*gate
        if name=="Global":
            gate=gate.mean(1,True).expand_as(gate)
            gain=gain.mean(1,True).expand_as(gain)
        if name=="Late":gate=gate*margin.sigmoid()
        inner=base*gain[...,None]
        diff=f[:,:,S]-inner
        value=inner+gate[...,None]*diff
        pred=ctr(value.sum(1))
        if not report:return pred
        return pred,(inner,diff,gate,margin,base,gain,a)


def loss(model,row):
    *parts,tgt,exposure=row
    pred,(base,diff,gate,margin,_,_,_)=model(parts,True)
    actual=torch.linalg.vector_norm(pred*exposure[:,None]-tgt,dim=-1)*.25
    # For each band, estimate the signed improvement of a step toward
    # the state conditional on the current spatial estimator. The target
    # is a bounded version of the improvement, used only on old sources.
    norm=(diff.detach()*exposure[:,None,None])
    delta=tgt[:,None,:]-base.detach()*exposure[:,None,None]
    signed=((2.*delta-norm)*norm).mean(-1)
    amp=norm.square().mean(-1)
    ratio=(signed/(.006+amp+(delta.square().mean(-1)*.1))).tanh()
    calibration=(margin.tanh()-ratio).square().mean(1)
    w=.35 if model.name in ("Tilt","Late")else .06
    return (actual+w*calibration).mean()


def variants(model,data):
    pred,(base,diff,gate,margin,space,gain,a)=model(data,True)
    fields=data[0]
    cert=data[-1][:,7]
    state=base+diff
    def combine(y):return ctr(y.sum(1))
    def use(b,c):return combine(b+(state-b)*c[...,None])
    no_reader=a.clone()
    no_reader[:,:,R]=0.
    no_reader=no_reader/no_reader.sum(2,True).clamp_min(1.e-20)
    alt=(no_reader[...,None]*fields).sum(2)*gain[...,None]
    conservative=gate*(margin>0.).float()
    y=(pred,combine(base),combine(space),use(base,cert[:,None]),use(alt,gate),
       combine(fields[:,:,R]),use(base,conservative),use(base,gate.mean(1,True)),combine(state))
    signals=torch.stack((gate.mean(1),margin.tanh().mean(1),gain.mean(1),a[:,:,R].mean(1),
                     a[:,:,-1].mean(1),rms(pred-combine(base))),1)
    return torch.stack(y,1),signals
