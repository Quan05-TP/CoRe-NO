"""Align phase and scale by solving for the two-sided exterior innovation.

For each time direction a source-only predictor computes residuals of the
observed points. Their difference cancels the current signal, their sum
isolates the unexplained signal. A shared signed block uses the products
of filtered features to transport the in-phase and quadrature pieces.
The signed innovation is reconstructed in a *complete* spatial basis.
No boundary values at the destination or future readings are used.
"""
import numpy as np
import torch
from torch import nn
from . import innovation,orbit,laws,pack,multi,layout
from .operator import register
from .source import rms

def maps(g,plan):
    # Forward and backward regression projections. At the first or last
    # timestamp the missing past/future estimator is the normalized origin.
    _,past=innovation.increments(plan,g,"Causal")
    _,future=innovation.increments(plan,g,"Reverse")
    _,far=innovation.increments(plan,g,"Inward")
    _,allpts=innovation.increments(plan,g,"All")
    I=torch.eye(len(plan),device=g.device)
    # Odd-in-time and even-in-time parts, neither requiring new readings.
    M=torch.stack([I,(future-past)*.5,I-.5*(future+past),I-far,I-allpts])
    v=((M.double().transpose(-1,-2)@g)*M.double().transpose(-1,-2)).sum(-1)
    return (M/(v[:,None,:].clamp_min(.0)+.006).sqrt()).float()

def matrices(p,n):
    q=multi.padded(p)
    if n==8 and np.any(p[:,3]):raise ValueError("components rotate under a swap")
    mat,out,sign=orbit.tables(q,n==8)
    if n==4:
        # Vertical inversion changes temperature and vertical velocity.
        parity=multi.parity(p)
        parity[:,p[:,3]==0]*=np.array([1,1,-1,-1])[:,None]
        mat=mat*torch.as_tensor(parity)[:,None,:]
    else:sign=torch.ones_like(sign)
    rate=orbit.rates(p[p[:,3]==0,:3])
    sel=torch.eye(len(p))[:,p[:,3]==0]
    return mat,out,sign,sel@rate

class Interference(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.norm=nn.LayerNorm(h)
        self.first=nn.Linear(h,h*2)
        self.second=nn.Linear(h,h*2)
        self.finish=nn.Linear(2*h,h)
        self.res=nn.Parameter(torch.ones(h)*.5)
    def forward(self,h):
        u,v=self.first(self.norm(h)).chunk(2,dim=-1)
        a,b=self.second(self.norm(h)).chunk(2,dim=-1)
        pair=torch.cat([u*a+v*b,v*a-u*b],dim=-1)
        return h+self.finish(pair)*self.res

class Bridge(nn.Module):
    def __init__(self,plan,g,group=8,kind="Both",h=160,depth=3):
        super().__init__()
        self.kind=kind
        self.group=group
        m,out,sign,rate=matrices(plan,group)
        s=m.shape[1]
        self.s=s
        bank=maps(g,plan).cpu()
        subset={"Both":(0,1,2),"Point":(0,4),"Unseen":(0,3),"Bare":(0,),
                "Reverse":(0,),"Full":(0,1,2,3,4),"Forward":(0,)}.get(kind,(0,1,2))
        x=bank[list(subset)]
        if kind in ("Reverse","Forward"):
            a,_=innovation.increments(plan,g,"Reverse" if kind=="Reverse"else"Causal")
            x=torch.cat([x,a[None].cpu()])
        self.channels=len(x)
        reg=dict(mat=m.view(-1,75).T,scatter=x.transpose(1,2).flatten(0,1).T,
                 mask=m.abs().sum(-1),out=out,sign=sign,
                 rate=rate,dct=laws.dct())
        register(self,reg)
        self.start=nn.Linear((1+self.channels)*s+2*self.channels+4,h)
        self.layers=nn.ModuleList([Interference(h) for i in range(depth)])
        if kind=="Real":
            self.layers=nn.ModuleList([nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h*3),
                nn.SiLU(),nn.Linear(h*3,h))for i in range(depth)])
        self.head=nn.Linear(h,32)
        self.head.weight.data.mul_(.18)
        self.head.bias.data.zero_()

    def components(self,z):
        # Re-index all features together. Input size remains 75.
        n=self.group
        r=rms(z@self.rate)
        v=rms(z[:,:8]-z[:,8:16])
        x=(z@self.scatter).view(len(z),self.channels,75)
        e=rms(x)
        xx=x/(.10+e)
        a=torch.cat([r,v,e[:,:,0]],1)
        c=torch.cat([a,.25*a.log()],1)
        rows=(xx@self.mat).view(len(z),self.channels,n,self.s).transpose(1,2)
        u=self.start(torch.cat([rows.flatten(2),self.mask.expand(len(z),-1,-1),
                                c[:,None].expand(-1,n,-1)],-1))
        for layer in self.layers:
            u=layer(u) if self.kind!="Real" else u+layer(u)
        y,weight=self.head(u).chunk(2,2)
        if self.kind!="Direct":y=y@self.dct.T
        ix=self.out.expand(len(z),-1,-1)
        p=y.gather(2,ix)*self.sign[None,:,None]*(r+.002)[:,None].pow(.73)
        mass=weight.gather(2,ix).softmax(1)
        return (mass*p).sum(1),p,mass
    def forward(self,z):return self.components(z)[0]
