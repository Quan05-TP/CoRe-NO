"""Forecast the value of a specific measurement before it is made.

Build paired loss differences on exterior tasks between each optional
block and the *same* counterfactual average. The direct packet readers
need no local refit. History readers fit solely on the opposite side.
Leave the current optional union outside the decision feature builder.
"""
from itertools import combinations
import torch
from torch import nn
from torch.nn import functional as F
from . import exterior70 as ex,innovation69 as old,hull70 as hull
from .episodes69 import meanfree as center

STRATEGIES=("RegretField","NoAnalog","NoProxy","NoPilot","PilotMLP","DirectCost",
            "Selection","PairWin")
COMMON=40
K=ex.K
A=6
STATIC=3*K+6
LOCAL=2*K+2
FEATURES=COMMON+A*(STATIC+LOCAL)
EXTRA=("Empirical","LocalCost","Minimax","PilotPrior","BlindClock","ReverseTime")


def pilot(g,x,p):
    oldscale,f,_=old.pilot(x[:,:,0,:27])
    scale,j,h=old.pilot(p)
    sim=ex.dot(j,f).abs()
    w=(sim*6.).softmax(-1)
    peak=sim.amax(-1,True)
    change=scale.log()-oldscale.log().mean(1,True)
    s=torch.cat((h,torch.full_like(peak,float(g==14)),peak,change),-1)
    assert s.size(-1)==COMMON
    return s,w,oldscale


def historical(g,a,x,y,base,raw=None):
    """Risk of each reader on translated problems, in common physical units."""
    # An extra exterior column keeps tensor and dtype handling identical to
    # the purchased case. Discard it before all decision calculations.
    v,_,_,_=ex.support(g,a,x,y,x[:,:1],base,raw)
    return hull.risk(v[:,:ex.H]-y.unsqueeze(-2))


def assemble(g,x,p,loss):
    # B h a k, same target in all comparisons. Normalization and all
    # shrinkage statistics below depend only on old exterior measurements.
    s,w,u=pilot(g,x,p)
    flat=loss[:,:,0,1].unsqueeze(-1)
    amp=(flat+u).mean(1,True).clamp_min(1.e-16)
    value=loss/amp.unsqueeze(-2)
    def gather(v):return (w@v.flatten(2)).reshape(len(s),s.size(1),A,-1)
    action=value-value.mean(2,True)
    v=action.reshape(len(s),4,2,4,A,K)
    risk=v.mean(3).flatten(1,2)
    mean=risk.mean(1)
    worst=risk.amax(1)
    mag=value.mean(1)
    # Per-proxy envelope, close competitor and robust deficit relative
    # to the layouts that perform best for their own reader.
    regret=value-value.amin(2,True)
    bench=regret.mean(1)
    winner=(regret==0.).float().mean(1)
    a=action[...,0:1]
    late=v[:,2:,:,:,:,0].mean((1,2,3))-v[:,:2,:,:,:,0].mean((1,2,3))
    side=v[:,:,:,:, :,0].mean((1,3))
    gap=(side[:,0]-side[:,1]).abs()
    logprice=amp.log()-u.log().mean(1,True)
    static=torch.cat((mean,worst,mag,bench[:,:,0:1],winner[:,:,0:1],late.unsqueeze(-1),gap.unsqueeze(-1),
          ex.rms(a.transpose(1,2).squeeze(-1)),logprice.expand(-1,A,-1)),-1)
    local=torch.cat((gather(action),gather(regret),gather((regret[...,0:1]==0.).float()),
                     gather(a.square()).clamp_min(0.).sqrt()),-1)
    z=torch.cat((static[:,None].expand(-1,p.size(1),-1,-1),local),-1)
    assert static.size(-1)==STATIC and local.size(-1)==LOCAL
    out=torch.cat((s,z.flatten(2).asinh()),-1)
    return out.clamp(-12.,12.)


@torch.no_grad()
def explain(g,x,y,p,base):
    assert x.shape[1:]==(32,A,75)and p.size(-1)==27
    values=torch.stack([historical(g,a,x[:,:,a],y,base)for a in range(A)],2)
    return assemble(g,x,p,values)


class Decision(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in STRATEGIES
        self.name=name
        mask=torch.ones(FEATURES)
        layout=mask[COMMON:].view(A,-1)
        if name=="NoAnalog":
            layout[:,STATIC:]=0.
            mask[38:COMMON]=0.
        if name in ("NoProxy","PilotMLP"):mask[38:]=0.
        if name=="NoPilot":
            mask[:37]=0.
            mask[38:COMMON]=0.
            layout[:,STATIC:]=0.
        self.register_buffer("mask",mask)
        self.register_buffer("identity",torch.eye(A))
        self.net=nn.Sequential(nn.Linear(COMMON+STATIC+LOCAL+A,144),nn.SiLU(),
              nn.Linear(144,96),nn.SiLU())
        self.contrast=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,4))
        if name in ("PilotMLP","DirectCost"):
            del self.net,self.contrast
            self.direct=nn.Sequential(nn.Linear(FEATURES,192),nn.SiLU(),nn.Linear(192,128),
                                      nn.SiLU(),nn.Linear(128,A*4))

    def forward(self,features):
        z=features*self.mask
        if hasattr(self,"direct"):return self.direct(z).reshape(-1,A,4)
        h=z[:,:COMMON,None].transpose(1,2).expand(-1,A,-1)
        d=z[:,COMMON:].reshape(-1,A,STATIC+LOCAL)
        state=self.net(torch.cat((h,d,self.identity.expand(len(z),-1,-1)),2))
        mean=state.mean(1,True)
        return self.contrast(torch.cat((state-mean,state+mean),-1))

    def scores(self,z):
        s=self(z)
        if self.name=="Selection":return s[:,:,2]
        if self.name=="PairWin":return s[:,:,3]
        return -s[:,:,0]


def objective(net,row,weight=.36):
    scores=net(row[:,:FEATURES])
    cost=row[:,FEATURES:FEATURES+A]
    flat=row[:,FEATURES+A:]
    gap=cost-cost.mean(1,True)
    win=(cost<flat).float()
    # Shared denominators avoid rewarding a method for making very large
    # errors on alternatives that it chooses not to purchase.
    pair=(cost[:,:,None]<cost[:,None,:]).float().sum(-1)/5.
    oracle=(cost==cost.amin(1,True)).float()
    if net.name=="PairWin":return F.binary_cross_entropy_with_logits(scores[:,:,3],pair)
    if net.name=="Selection":return -(scores[:,:,2].log_softmax(1)*oracle/oracle.sum(1,True)).sum(1).mean()
    pred=scores[:,:,0]
    mse=(gap-(pred-pred.mean(1,True))).square().mean()
    if net.name=="DirectCost":return mse
    benefit=F.binary_cross_entropy_with_logits(scores[:,:,1],win)
    freq=F.binary_cross_entropy_with_logits(scores[:,:,3],pair)
    return mse+.009*benefit+.009*freq
