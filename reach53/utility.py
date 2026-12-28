"""Observed-value design via paired simulator outcomes.

Estimate the relative loss for each of 45 *joint* actions given only common
measurements. Train a direct control with the identical target and capacity.
The zero-action comparator is a fixed design, not available for free.
"""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import ACTIVE, PAIRS
from .source import INDEX, draw, pack
from .decision import Design, common_features
from .fields import physical


def shared(obs, stamp, layout):
    return torch.cat([obs[:,:,:23].flatten(1),torch.full_like(stamp, ACTIVE.index(layout)),stamp],1)


def expand_packet(obs, stamp, layout):
    n = len(obs)
    pairs = torch.as_tensor(PAIRS, dtype=torch.int64, device=obs.device)
    idx = torch.tensor([INDEX[layout,j] for j in range(45)],device=obs.device)
    selected = obs.index_select(2,(pairs+23).flatten()).reshape(n,3,45,2).transpose(1,2)
    core = obs[:,None,:,:23].expand(-1,45,-1,-1)
    x = torch.cat([core,selected],3).flatten(2)
    return torch.cat([x,idx[None,:,None].expand(n,-1,-1),stamp[:,None].expand(-1,45,-1)],-1)


def rms(z):
    return z.square().mean(-1).sqrt()


def cost(pred,y):
    err = pred-y
    return .2*rms(err)+.8*rms(err-err.mean(-1,True))


@torch.no_grad()
def paired(reader, obs, y, stamp, layout, cap=512):
    packet = expand_packet(obs,stamp,layout)
    pred = torch.cat([reader(p)[:,0] for p in packet.flatten(0,1).split(cap)]).view(-1,45,16)
    return cost(pred,y[:,None,0])


class Value(nn.Module):
    def __init__(self,method):
        super().__init__()
        assert method in ("Conditional","DirectValue","NoResidual")
        self.method=method
        self.global_net=nn.Sequential(nn.Linear(222,256),nn.LayerNorm(256),nn.SiLU(),
                                      nn.Linear(256,192),nn.LayerNorm(192),nn.SiLU())
        self.action=nn.Sequential(nn.Linear(61,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,64))
        self.local=nn.Linear(192,64)
        self.geometry=nn.Parameter(.05*torch.randn(45,64))
        self.out=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,2))
        self.unrestricted=nn.Linear(192,45)

    def forward(self,g,f,s):
        method=self.method
        if method=="DirectValue":
            # Block all propagated features while retaining public clocks,
            # geometry and the same raw observations.
            g=torch.cat([g[:,:118],g[:,118:156]*0.,g[:,156:]],1)
            f=0.*f
        x=self.global_net(g)
        a=self.action(f)+self.geometry[None]
        v=self.local(x)[:,None].expand_as(a)
        delta,confidence=self.out(torch.cat([v*a,a],-1)).unbind(-1)
        estimate=self.unrestricted(x)+delta
        if method=="Conditional":
            estimate=estimate+8.*(s-s.mean(1,True))
        return estimate,confidence

    def loss(self,g,f,s,L):
        est,conf=self(g,f,s)
        # Payoff normalization by the per-trajectory average of action
        # costs removes concentration on high-amplitude simulator families.
        target=(1.-(L+1.e-7)/(L.mean(1,True)+1.e-7)).clamp(-1.,1.)*8.
        adv=target-target.mean(1,True)
        pred=est-est.mean(1,True)
        r=F.smooth_l1_loss(pred,adv,beta=.3)
        event=F.binary_cross_entropy_with_logits(conf,(adv>0.).float())
        return r+.05*event


def draws(phase, slot, batches, n, device):
    # Disjoint from the generator seeds in training, selection and calibration.
    for i in range(batches):
        code=(i+slot)%6
        family=((i//6)*7+slot*3+code*5)%16
        layout=ACTIVE[code]
        seed=570000000+phase*1000000+slot*10000+i
        gen=physical if i//96%2==1 else draw
        yield layout,gen(layout,n,family,seed,device)


def assemble(reader,design,source,device):
    columns=[]
    for l,(obs,y,t) in source:
        common=shared(obs,t,l)
        g,f,s,d=design(common)
        L=paired(reader,obs,y,t,l)
        columns.append((g,f,s,d,L,common[:,69].long()))
    bank=tuple(torch.cat(v) for v in zip(*columns))
    if any(not torch.isfinite(q).all() for q in bank):
        raise ValueError("ill conditioned utility labels")
    return bank


def fit(kind,bank,steps,seed,batch=128):
    g,f,s,_,L,_=bank
    torch.manual_seed(seed)
    policy=Value(kind).to(g.device)
    optim=torch.optim.AdamW(policy.parameters(),lr=.00055,fused=g.is_cuda,capturable=g.is_cuda)
    order=torch.randint(len(g),(steps,batch),generator=torch.Generator(device=g.device).manual_seed(seed+1),
                        device=g.device)
    idx=torch.empty_like(order[0])
    def update():
        optim.zero_grad(set_to_none=True)
        loss=policy.loss(*(x.index_select(0,idx)for x in (g,f,s,L)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(),2.)
        optim.step()
        return loss.detach()
    for i in range(steps):
        idx.copy_(order[i])
        if i>=8 and g.is_cuda:
            if i==8:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    loss=update()
            graph.replay()
        else:loss=update()
    if not loss.isfinite():raise ValueError(kind)
    return policy.eval()


def fixed_design(bank):
    g,f,s,_,L,code=bank
    assert all((code==i).any()for i in range(6))
    # Optimize source-average *actual cost* with the same budget.
    return torch.stack([L[code==i].mean(0).argmin()for i in range(6)])


@torch.no_grad()
def actions(bank,fixed,policies):
    g,f,s,d,L,code=bank
    selection={"Original":torch.zeros_like(code),
               "Variance":d.argmax(-1),"Reduction":s.argmax(-1),
               "Fixed":fixed.index_select(0,code)}
    for k,model in policies.items():
        selection[k]=torch.cat([model(*a)[0].argmax(1)for a in zip(g.split(256),f.split(256),s.split(256))])
    return selection


def diagnose(bank, fixed, policies):
    L=bank[4]
    idx=actions(bank,fixed,policies)
    # The expectation under uniform randomization is exact.
    vals={k:L.gather(1,v[:,None]).squeeze(1)for k,v in idx.items()}
    vals["UniformMean"]=L.mean(1)
    vals["Hindsight"]=L.min(1).values
    return {k:float(x.mean().item()) for k,x in vals.items()}
