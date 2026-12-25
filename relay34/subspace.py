"""Supervised recovery subspaces conditioned on competing source laws.

Every transform is fitted under the training clock, solely on simulators.
The fitted directions couple a whitened exterior to a signed change
across a hidden strip. A data-dependent block rotation can move a
signal between neighboring predictive directions. No hidden change
is available for the individual inference call.
"""
import math
import torch
import numpy as np
from torch import nn
from continuum25 import channels as C
from . import continuation as A

NAMES=("Rotate","Channels","Aligned","Break","Context","Raw","Recover",
       "Plain","JointRisk","NoPhase","UnitFree","Fitted","Narrow","NoMean",
       "Whitened","StaticMap","PlainWide","RotateWide","Learned","Random")
SIZE=(118784,49152,79872)


def sources(data):
    assert tuple(len(q)for q in data)==SIZE
    a,b,c=data
    # Different training distributions for the conditioned directions.
    # The acquisition geometry and clock are common to all views.
    # No training block name is supplied to the per-example network.
    return (a[:65536:2],a[1:65536:2],a[-20480:],
            b[:24576],b[24576:],c[0:55296].view(-1,2,4,4,235)[:,0].flatten(0,1),
            c[0:55296].view(-1,2,4,4,235)[:,1].flatten(0,1),c[55296:])


def solve(cov,rank=64):
    """Regularized reduced rank regression and predictive fractions."""
    a=cov[:168,:168]
    d=cov[168:,168:]
    b=cov[:168,168:]
    l,q=torch.linalg.eigh(a)
    w=(q*(l.clamp_min(0.)+.007).rsqrt())@q.T
    u,s,vt=torch.linalg.svd(w@b,full_matrices=False)
    top=vt[:rank]
    power=(top*(top@d)).sum(1).clamp_min(1.e-12)
    gain=(s[:rank].square()/power).clamp(0.,1.)
    z=w@u[:,:rank]
    return z,s[:rank],top,gain


@torch.no_grad()
def modes(enc,data,rank=64):
    if data is None:
        return (torch.zeros(168,8*rank),torch.zeros(8*rank),
             torch.zeros(8*rank,160),torch.zeros(8*rank))
    stats=[]
    dev=data[0].device
    for a in sources(data):
        # Spread rows over source times, sizes and cameras.
        ix=torch.linspace(0,len(a)-1,8192,device=dev).round().long()
        t=torch.arange(len(ix),device=dev)//7%4
        blocks=a[ix,t]
        cov=torch.zeros(328,328,dtype=torch.float64,device=dev)
        for v in blocks.split(1024):
            x=v[:,:75].double()
            y=v[:,75:].double()
            f,_,sign,r=enc.features(x)
            p=y[:,enc.undo]*sign/r[:,None]
            p=p.clamp(-9.,9.)
            q=torch.cat([f,p],2).flatten(0,1)
            cov.add_(q.T@q)
        # Small dense linear algebra is carried out on CPU for
        # reproducibility. This synchronization is also charged.
        stats.append(solve(cov.cpu()/(len(ix)*4.),rank))
    return tuple(torch.cat(v,axis).float()for v,axis in zip(zip(*stats),(1,0,0,0)))


def permute(matrix,seed=3410287):
    rng=torch.Generator(device="cpu").manual_seed(seed)
    q=matrix.view(8,-1,160)
    return torch.stack([a[torch.randperm(len(a),generator=rng)]for a in q]).reshape_as(matrix)



def quarter(x):
    r,i=x[...,::2],x[...,1::2]
    return torch.stack((-i,r),-1).flatten(-2)


class Reader(nn.Module):
    def __init__(self,style,data=None,width=None,rank=64):
        super().__init__()
        assert style in NAMES
        w=width or (512 if style.endswith("Wide")else 256 if style=="Narrow"else 384)
        self.style=style
        self.m=8*rank
        self.enc=A.Lift(data,native=style!="UnitFree")
        self.register_buffer("core",self.enc.core.clone())
        self.use=style not in ("Plain","PlainWide","Raw","Learned","Random")
        self.simple=style in ("Plain","PlainWide")
        self.twist=style not in ("Channels","Aligned","Plain","PlainWide","StaticMap","Fitted","Context")
        self.conditional=style not in ("StaticMap","Fitted")
        self.free=style not in ("Fitted","Recover","Context")
        self.add=style not in ("NoMean","Raw","Learned","Random","Context","Plain","PlainWide")
        self.risk=style=="JointRisk"
        if self.use:
            u,s,v,p=modes(self.enc,data,rank)
            if style=="Break":v=permute(v)
            self.register_buffer("analysis",u)
            self.register_buffer("synthesis",v)
            self.register_buffer("gain",s)
            self.register_buffer("ident",p)
        elif not self.simple:
            # Same count, no fitting to the population cross-covariance.
            u=torch.randn(168,self.m)/math.sqrt(168)
            v=torch.randn(self.m,160)/math.sqrt(self.m)
            if style=="Random":
                self.register_buffer("analysis",u)
                self.register_buffer("synthesis",v)
            else:
                self.analysis=nn.Parameter(u)
                self.synthesis=nn.Parameter(v)
        self.attach=not self.simple and style not in ("Aligned","StaticMap","Raw")
        f=432+(self.m if self.attach else 0)
        self.body=nn.Sequential(nn.Linear(f,w),*(C.Unit(w)for _ in range(3)),nn.LayerNorm(w))
        if self.free:
            self.out=nn.Sequential(nn.Linear(w,2*w),nn.SiLU(),nn.Linear(2*w,160))
        if not self.simple:
            if self.conditional:self.gate=nn.Linear(w,self.m*(2 if self.twist else 1))
            self.select=nn.Linear(w,8)
        self.score=nn.Sequential(nn.Linear(w+32,128),nn.SiLU(),nn.Linear(128,10))

    def forward(self,x):
        f,_,sign,t=self.enc(x)
        if not self.simple:
            src=f[...,:168]if self.use else f[...,168:336]
            # Source-specific whitened projection, computed on each
            # example and each observed orientation independently.
            z=(src@self.analysis).clamp(-8.,8.)
            if self.attach:
                feature=z.abs()if self.style=="Whitened"else z
                f=torch.cat([f,feature],2)
        h=self.body(f)
        update=0. if not self.free else self.out(h)
        if not self.simple:
            weights=self.select(h).softmax(-1)
            if self.style=="StaticMap":weights=weights*0.+.125
            if self.use:
                a=z*self.gain
                b=z*(self.ident+.034).sqrt()
            else:a=z;b=z
            val=a if self.add else 0.
            if self.conditional:
                control=self.gate(h)
                if self.twist:
                    cos,sin=control.chunk(2,-1)
                    change=cos*b+sin*quarter(b)
                else:change=control*b
                val=val+change*.72
            # A single data-derived source attention, followed by a
            # signed, input-dependent mixing within that source.
            if self.style=="Context":val=control
            v=(val.unflatten(2,(8,-1))*weights[...,None]).flatten(2)
            action=v@self.synthesis
            update=update+action
        norm=(40.*t)
        aligned=update.gather(2,self.enc.undo[None].expand(len(x),-1,-1))*sign
        field=aligned*norm[:,None]
        pred=field.mean(1)
        b=aligned.detach().index_select(2,self.core)
        m=b.mean(1)
        state=h if self.risk else h.detach()
        aux=torch.cat((state.mean(1),m,(b-m[:,None]).square().mean(1).sqrt()),1)
        probe=self.score(aux.clamp(-10.,10.))
        return pred,(field,norm,probe)


def loss(p,y,q,net):
    view,scale,probe=q
    take=lambda a:a.index_select(-1,net.core)
    delta=take(p-y)
    ref=take(y)
    rms=A.rms
    err=rms(delta,.000015)
    truth=rms(ref,.000015)
    ent=rms(y,.00001)
    w=.42/scale.clamp_min(.035)+.42*(ent+.012).rsqrt().clamp(.22,5.)+.16
    value=err+.32*rms(p-y,.00004)+.095*rms(view-y[:,None],.0001).mean(1)
    if net.style!="NoPhase":
        a=A.phase(p)
        b=A.phase(y)
        u=(a*b).mean(1,keepdim=True)
        floor=(.04*ent.square()).square()
        coherence=u/(rms(a,1.e-13).square()+floor).sqrt()/rms(b,1.e-12)
        value=value+.076*ent*(1.-coherence)
    # Train separate heads for the probability of a win and the
    # expected signed improvement. The latter can be negative.
    a=take(p.detach())
    e=err.detach()
    unit=(scale+.015).detach()
    l=(ref*a).mean(1,keepdim=True)/(truth*rms(a,1.e-10))
    hard=torch.cat([e<truth,e<.8*truth,e<.5*truth,l>0.,l>.5,l>.8],1).float()
    d=(truth-e)
    soft=torch.cat((d/unit,truth/unit,d/truth,e/unit),1).clamp(-6.,6.)
    k=nn.functional.binary_cross_entropy_with_logits(probe[:,:6],hard)
    k=k+nn.functional.smooth_l1_loss(probe[:,6:],soft.detach())
    return (value*w).mean()+.03*k
