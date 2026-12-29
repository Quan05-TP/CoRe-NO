"""Pilot-only information acquisition from a complete graph of paired regrets."""
import torch
from torch import nn
from torch.nn import functional as F

from .aperture import COMMON,N,NAMES
from .aperture_source import choose
from .frontier_source import SLOTS,BLOCKS,COUNT
from .horizon_policy import (Choose,public_unit,norm,deviation,LENGTH,POLICY as OLD,
                             objective as old_loss)

EXTRA=("Exchange","Anchor","Unweighted")
POLICY=EXTRA+OLD
ORDERS=POLICY+NAMES+("Source",)
PAIRS=tuple((i,j)for i in range(N)for j in range(i+1,N))
L=len(PAIRS)
OFFSET=LENGTH+2+2*N
BASE=393216


def strata(n,device):
    assert n==BASE+SLOTS*COUNT
    prev=torch.arange(BASE,device=device)%2
    extra=(torch.arange(BLOCKS,device=device)%8<6).long()
    return torch.cat((prev,extra.repeat_interleave(COUNT//BLOCKS).repeat(SLOTS)))


@torch.no_grad()
def trial(batch,net):
    opts=torch.arange(N,device=batch.device)[None].expand(len(batch),-1)
    # Pair every simulated outcome before any conditioning on a selected arm.
    pred=deviation(torch.stack([net(choose(batch,a))for a in opts.unbind(1)],1).double())
    y=deviation(batch[:,-16:].double())
    raw=norm(pred-y[:,None])
    size=public_unit(batch.double())[:,None]+.01
    dist=norm(pred[:,:,None]-pred[:,None])/size[:,:,None]
    loss=raw/size
    motion=torch.triu_indices(N,N,1,device=batch.device)
    pair=dist[:,motion[0],motion[1]]
    return torch.cat((loss,norm(y)[:,None]/size,dist[:,0],pair,raw),1).float()


@torch.no_grad()
def rewards(sample,net):
    a=strata(len(sample),sample.device)
    rows=torch.cat([trial(x,net)for x in sample.split(1024)])
    z=torch.cat([sample[:,:LENGTH],a[:,None].float(),rows],1)
    assert z.shape==(len(sample),OFFSET+L+N)and torch.isfinite(z).all()
    y=z[:,LENGTH+1:LENGTH+1+N]
    left,right=torch.triu_indices(N,N,1,device=y.device)
    m=z[:,OFFSET:OFFSET+L]
    assert ((y[:,left]-y[:,right]).abs()<=m+2.e-6*(1+y[:,left]+y[:,right])).all()
    return z


def incidence(name):
    a=torch.tensor(PAIRS)
    q=F.one_hot(a[:,0],N)-F.one_hot(a[:,1],N)
    mask=(a[:,0]==0).float() if name=="Anchor"else torch.ones(L)
    return q.float(),mask


class Pair(Choose):
    def __init__(self,name,d=144):
        super().__init__("Both",d)
        assert name in EXTRA
        self.name=name
        self.output=nn.Linear(d,2*L+N+1)
        a,b=incidence(name)
        self.register_buffer("arcs",a,persistent=False)
        self.register_buffer("mask",b,persistent=False)

    def outputs(self,x):
        s=self.regress(self.feature(x))
        z=self.output(s+self.refine(s))
        return z[:,:L],F.softplus(z[:,L:2*L]),F.softplus(z[:,2*L:])

    def scores(self,x):
        a,b,c=self.outputs(x)
        # q_ij > 0 favors i. Project the antisymmetric gains on a vector
        # of action scores. The star graph has the exact potential with
        # utility zero for the anchor. No deployment trial features.
        w=a.tanh()*b
        if self.name=="Anchor":value=torch.cat([w[:,:1]*0.,-w[:,:N-1]],1)
        else:value=(w@self.arcs)/N
        return value,c[:,:N]/c[:,N:].clamp_min(1.e-5)


def build(name):return Pair(name)if name in EXTRA else Choose(name)


def objective(net,z,weight=.36):
    if net.name in OLD:return old_loss(net,z,weight)
    a,b,c=net.outputs(z[:,:LENGTH])
    y=z[:,LENGTH+1:LENGTH+1+N]
    m=z[:,OFFSET:OFFSET+L]
    diff=-y@net.arcs.T
    r=(diff/m.clamp_min(1.e-8)).clamp(-1.,1.)
    ce=F.binary_cross_entropy_with_logits(2*a,.5+.5*r,reduction="none")
    if net.name=="Unweighted":factor=.025
    else:factor=m
    cost=net.mask*(factor*ce+.15*(b-m).square())
    aux=(c-z[:,LENGTH+1:LENGTH+N+2]).square().mean()
    return cost.sum(1).mean()/net.mask.sum()+.08*aux


@torch.no_grad()
def decide(models,x,prior):
    scores=[]
    risks=[]
    for name in POLICY:
        u,r=models[name].scores(x)
        assert torch.isfinite(u).all()and torch.isfinite(r).all()and r.min()>=0.
        scores.append(u.argmax(-1))
        risks.append(r)
    const=torch.arange(N,device=x.device)[None].expand(len(x),N)
    a=torch.cat([torch.stack(scores,1),const,prior[x[:,COMMON].long(),None]],1)
    assert a.shape==(len(x),len(ORDERS))
    return a,torch.stack(risks,1)
