"""What does the optional block reveal beyond the pilot?

Every fit inside this file uses earlier, exterior readings only. The
current pilot is the sole contemporary input. All six *old* blocks are
priced. Forecasting after purchase takes place in a separate stage.
"""
import torch
from torch import nn
from torch.nn import functional as F
from . import secant69 as s
from .episodes69 import energy,meanfree as center

STRATEGIES=("Innovation","PilotMLP","HistoryMLP","ActionMLP","NoResidual",
            "NoLocal","MeanRisk","NoTail","NoJoint")
# Numbers of pilot scalars, fixed history summaries, and local summaries.
COMMON=40
STATIC=13
LOCAL=9
FEATURES=6*(STATIC+LOCAL)+COMMON
TARGETS=7


def pilot(v):
    z=v.reshape(*v.shape[:-1],3,9)
    t=z[...,2,:]-z[...,1,:]
    x=center(z[...,2,:]-z[...,2,:1])
    c=t-(z[...,1,:]-z[...,0,:])
    u,(a,b,d)=s.signalf((t,x,c))
    k=torch.cat((a*.72,b*.48,d*.5),-1)
    m=torch.cat((s.logratio(energy(t),energy(x)),s.logratio(energy(c),energy(t)),
                 s.logratio(energy(center(t)),u),s.cos(t,x),s.cos(t,c),s.cos(x,c),
                 (s.norm(t)**4).sum(-1,True),(b**4).sum(-1,True),
                 (d**4).sum(-1,True),t.mean(-1,True).abs()/u),-1)
    # Canonical sign is needed only for the direct pilot control/features.
    raw=torch.cat([s.norm(z)for z in (t,x,c)],-1)
    sign=raw.gather(-1,raw.abs().argmax(-1,True)).sign()
    return u,k,torch.cat((m,raw*sign),-1)


def gram(a,b):
    u=s.dot(a,b)
    return u*(.8+.2*u.square())


def block(x):
    return x[:,torch.as_tensor(s.GROUPS,device=x.device)]


def project(g,a,v):
    # Extra block in the common motion coordinates, but with the pilot
    # components excluded. Center spatial levels with the measured pilot.
    plan=s.layout("Cavity",g)[a]
    t,_,_=s.differ(v,plan)
    extra=t[...,9:]
    ref=v[...,18:27].mean(-1,True)
    field=v[...,27:]-ref
    return torch.cat((s.norm(center(extra))*.8,s.norm(field)*.6),-1)


def stats(yp,w,partial,tgt,kextra,K,cross):
    # Regress out what was already visible in 27 readings, both in the
    # candidate features and the past response. Ridge fit in the remainder.
    eye=torch.eye(8,device=K.device,dtype=K.dtype)
    R=eye-K@w
    innovation=R@kextra@R.transpose(-1,-2)
    right=(cross-partial@kextra)@R.transpose(-1,-2)
    reg=s.solve(innovation,.135)
    correction=right@reg@(R@yp)
    before=partial@yp
    after=before+correction
    direct=(partial@(K+.11*eye)+cross)@s.solve(K+kextra,.15)@yp
    rad=energy(tgt)
    den=(rad+energy(before)+.001)
    old=energy(tgt-before)
    d=(old-energy(tgt-after))/den
    v=(old-energy(tgt-direct))/den
    raw=(rad-energy(tgt-direct))/(rad+.002)
    angle=s.cos(correction,tgt-before)
    leverage=(right*(right@reg)).sum(-1,True)
    return torch.cat((d,v,raw.clamp(-2.,1.),angle,leverage,energy(correction)/den,
                        (old-energy(tgt-after)).sign()),-1)


def explain(g,x,y,q):
    """x [B,32,6,75], y [B,32,16], current pilot q [B,J,27]."""
    u,p,desc=pilot(x[:,:,0,:27])
    now,k,h=pilot(q)
    signal=s.bounded(center(y)/u)
    yp=block(signal)
    tgt=yp.flip(1)
    split=block(p)
    K=gram(split,split)
    w=s.solve(K,.11)
    partial=gram(split.flip(1),split)@w
    ref=block(p).flip(1).flatten(1,2)
    # Nearness to the held validation instance, not to a fitted response.
    match=gram(k,ref)
    attn=(match.abs()*7.).softmax(-1)
    nu=match.abs().amax(-1,True)
    ratio=s.logratio(now,u.median(1,True).values)
    shared=torch.cat((h,nu*0.+float(g==14),nu,ratio),-1)
    assert shared.size(-1)==COMMON
    rows=[]
    for a in range(6):
        add=block(project(g,a,x[:,:,a]))
        out=stats(yp,w,partial,tgt,gram(add,add),K,gram(add.flip(1),add))
        means=out.mean(2)
        global_=torch.cat((means.mean(1),means[:,:,:3].amin(1),
                         means[:,:,:3].amax(1)-means[:,:,:3].amin(1)),1)
        local=attn@out.flatten(1,2)
        var=(attn@out[...,:2].flatten(1,2).square()-local[...,:2].square()).clamp_min(0.)
        rows.append(torch.cat((global_[:,None].expand(-1,q.size(1),-1),local,var),-1))
    full=torch.stack(rows,2)
    result=torch.cat((shared,full.flatten(2)),2).clamp(-12.,12.)
    assert result.size(-1)==FEATURES
    return result


def clean(v):
    w=v[:,COMMON:].reshape(-1,6,STATIC+LOCAL)
    return w[:,:,0],w[:,:,STATIC],w[:,:,2],w[:,:,4],w[:,:,1]


class Decision(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in STRATEGIES
        self.name=name
        mask=torch.ones(FEATURES)
        actions=mask[COMMON:].view(6,-1)
        if name=="PilotMLP":mask[38:]=0.
        if name=="HistoryMLP":
            mask[:COMMON]=0.
            actions[:,STATIC:]=0.
        if name=="NoLocal":
            actions[:,STATIC:]=0.
            mask[38:COMMON]=0.
        if name=="NoResidual":
            actions[:,[0,3,4,5,6,7,10,13,16,17,18,19,20]]=0.
        self.register_buffer("mask",mask,persistent=False)
        self.register_buffer("labels",torch.eye(6),persistent=False)
        self.encode=nn.Sequential(nn.Linear(COMMON,128),nn.SiLU(),nn.Linear(128,96))
        self.action=nn.Sequential(nn.Linear(STATIC+LOCAL+6,128),nn.SiLU(),nn.Linear(128,96))
        self.head=nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,3))
        if name in ("ActionMLP","PilotMLP","HistoryMLP"):
            del self.head,self.encode,self.action
            self.direct=nn.Sequential(nn.Linear(FEATURES,224),nn.SiLU(),
                            nn.Linear(224,192),nn.SiLU(),nn.Linear(192,18))

    def forward(self,z):
        obs=z*self.mask
        if hasattr(self,"direct"):
            return self.direct(obs).view(-1,6,3)
        p=self.encode(obs[:,:COMMON])
        v=obs[:,COMMON:].reshape(-1,6,STATIC+LOCAL)
        a=self.action(torch.cat((v,self.labels[None].expand(len(z),-1,-1)),2))
        u=a+p[:,None]
        if self.name=="NoJoint":
            h=(p[:,None].expand_as(a),a)
        else:
            h=(u,(a-a.mean(1,True))*(1.+p[:,None].tanh()))
        return self.head(torch.cat(h,2))

    def scores(self,z):
        out=self(z)
        loss=out[:,:,0]
        if self.name not in ("MeanRisk","NoTail"):loss=loss+.13*F.softplus(out[:,:,1])
        return -loss


def objective(net,row,weight=.36):
    # Source counterfactual outcomes only. Column six is the cost of flat.
    scores=net(row[:,:FEATURES])
    err=row[:,FEATURES:]
    reg=err[:,:6]-err[:,:6].mean(1,True)
    y=reg.clamp(-5.,5.)
    mse=(scores[:,:,0]-y).square().mean()
    if net.name=="MeanRisk":return mse
    tail=(F.softplus(scores[:,:,1])-y.relu()).square().mean()
    hit=(err[:,:6]<err[:,6:]).float()
    ce=F.binary_cross_entropy_with_logits(scores[:,:,2],hit)
    return mse+.36*tail+.009*ce
