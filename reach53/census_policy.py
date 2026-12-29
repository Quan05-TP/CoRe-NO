"""Decompose gain against a default purchase into opportunity and alignment.

For every action we use realized paired gains in *absolute* centered RMS.
An auxiliary hurdle estimate measures the loss left relative to the zero
field. Stop spending away from the spatially balanced design when the
estimated gain does not exceed a fraction of the expected swing.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .aperture import N,NAMES,COMMON
from .operator import dense
from .choice import build as old,objective as old_loss,features,FIELDS,LENGTH
from .horizon_policy import public_unit

NEW=("Reserve","NoMargin","NoShift","NoHurdle","NoRing","SwingOnly","SignOnly","Standardized")
OLD=("Fraction","Relative","Exchange","Both","Direct","Summary","Win","Paired")
POLICY=NEW+OLD
ORDERS=POLICY+NAMES+("Source",)
LEVEL=.095
STRATA=4


class Swing(nn.Module):
    def __init__(self,name,d=144):
        super().__init__()
        self.name=name
        assert name in NEW
        self.base=dense(FIELDS,d,d)
        self.block=dense(d,d,d)
        self.head=nn.Linear(d,STRATA*(1+2*(N-1))+2*N+1)

    def path(self,q):
        h=self.base(features(q,self.name!="NoRing"))
        a=self.head(h+self.block(h))
        v=a[:,:-2*N-1].reshape(len(q),STRATA,2*N-1)
        return v[:,:,0],v[:,:,1:N],F.softplus(v[:,:,N:]-3.),a[:,-2*N-1:-N-1],F.softplus(a[:,-N-1:]-1.2)

    def scores(self,q):
        post,s,b,odds,u=self.path(q)
        beta=post.softmax(1)[:,:,None]
        signed=s.tanh()*b
        m=(beta*signed).sum(1)
        jump=(beta*b).sum(1)
        shift=((beta*(signed-m[:,None]).square()).sum(1)+1.e-20).sqrt()
        if self.name=="NoShift":shift=shift*0.
        if self.name=="NoMargin":score=m
        else:score=m-LEVEL*jump-.35*shift
        if self.name=="SwingOnly":score=jump
        if self.name=="SignOnly":score=m/jump.clamp_min(1.e-6)
        pred=u[:,:N]/u[:,N:].clamp_min(1.e-6)
        # The odds estimate is a signed improvement relative to zero,
        # normalized by the sum of risks. Invert this scale for sorting.
        ratio=(-2.*odds.clamp(-4.,4.)).exp()
        if self.name!="NoHurdle":pred=ratio
        return torch.cat((score[:,:1]*0.,score),1),pred


def build(name):return Swing(name)if name in NEW else old(name)


def paired(z,raw=True):
    y=z[:,-N:]if raw else z[:,LENGTH+1:LENGTH+1+N]
    s=z[:,LENGTH].long()
    a=z[:,LENGTH+1:LENGTH+N+2]
    delta=y[:,:1]-y[:,1:]
    return s,a,delta


def objective(net,z,weight=.36):
    if net.name in OLD:return old_loss(net,z,weight)
    post,a,b,g,c=net.path(z[:,:LENGTH])
    s,values,delta=paired(z,net.name!="Standardized")
    m=delta.abs()
    label=(delta>0.).float()
    # Normalize inside groups only for the movement regressor. The main
    # signed rule targets the difference in actual errors within each group.
    loss=F.binary_cross_entropy_with_logits(2.*a,label[:,None].expand_as(a),reduction="none")
    group=F.one_hot(s,STRATA).float()
    signed=m[:,None]*loss
    scale=(b-m[:,None]).square()
    term=((signed+.15*scale).mean(-1)*group).sum(1)
    err=values[:,:N]
    signal=values[:,N:]
    denom=err+signal
    target=signal/denom.clamp_min(1.e-9)
    cost=F.binary_cross_entropy_with_logits(2.*g,target,reduction="none")*denom
    aux=(values-c).square().mean(1)
    coef=0. if net.name=="NoHurdle"else .022
    return (term+coef*cost.mean(1)+.05*aux).mean()+.008*F.cross_entropy(post,s)


@torch.no_grad()
def decide(models,x,prior):
    assert x.ndim==2 and x.shape[1]==LENGTH
    choices=[]
    risks=[]
    for name in POLICY:
        scores,risk=models[name].scores(x)
        assert torch.isfinite(scores).all()and torch.isfinite(risk).all()and risk.min()>=0.
        choices.append(scores.argmax(1))
        risks.append(risk)
    constants=torch.arange(N,device=x.device)[None].expand(len(x),N)
    q=torch.cat([torch.stack(choices,1),constants,prior[x[:,COMMON].long(),None]],1)
    assert q.shape==(len(x),len(ORDERS))
    return q,torch.stack(risks,1)
