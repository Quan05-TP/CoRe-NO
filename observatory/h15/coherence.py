"""Recover dynamics with coupled transformations of signal and propagation.

Transform coordinates AND time-local prediction errors. Each symmetry action
gets the global consensus as input via elementwise multiplication of a
signed feature with a gate conditioned on the invariant pooled features.
There are no test-specific fitted parameters. The decoder constructs an odd
part under a change of driving sign and a separately weighted even part.
"""
import torch
from torch import nn
import numpy as np
from . import orbit,innovation,layout,quotient,laws
from .operator import register
from .source import rms

def legs(plan,group):
    M,O,S=orbit.tables(plan,group==8)
    if group==4:M=M*S[:,None,None]
    else:S=torch.ones_like(S)
    return M,O,S

class Pool(nn.Module):
    def __init__(self,h,merge):
        super().__init__()
        self.merge=merge
        self.n=nn.LayerNorm(h)
        self.s=nn.Linear(h,h*2)
        self.c=nn.Linear(h,h)
        self.o=nn.Linear(h,h)
    def forward(self,x):
        f=self.n(x)
        u,v=self.s(f).chunk(2,2)
        if self.merge:v=v+self.c(f.mean(1,keepdim=True))
        return x+self.o(nn.functional.silu(v)*u)

class Coherence(nn.Module):
    def __init__(self,plan,g,kind="Pair",group=8,h=192,depth=4):
        super().__init__()
        self.variant=kind
        m,out,sign=legs(plan,group)
        f,_=innovation.increments(plan,g,kind="Causal")
        if kind in ("Raw","Blind"):f=torch.eye(75)
        if kind=="White":f=innovation.whitener(g)
        self.group=group
        self.s=m.shape[1]
        self.k=kind in ("Odd","Pair","Even")
        masks=m.abs().sum(-1)
        mat=m.reshape(-1,75).T
        register(self,dict(mat=mat,mask=masks,out=out,sign=sign,filter=f.cpu(),
            rate=orbit.rates(plan),dct=laws.dct()))
        self.entry=nn.Linear(self.s*3+8,h)
        self.layers=nn.ModuleList([Pool(h,merge=kind not in ("Solo","Blind"))for i in range(depth)])
        self.final=nn.Linear(h,48)
        self.final.weight.data.mul_(.21)
        self.final.bias.data.zero_()

    def features(self,z):
        x=z@self.filter
        r=rms(z@self.rate)
        d=rms(z[:,:8]-z[:,8:16])
        k=rms(x)
        v=rms(x[:,:8])
        a=torch.cat([r,d,k,v],1)
        info=torch.cat((a,a.log()*.25),1)
        amp=(r+.002).pow(.73)
        mat=(z@self.mat).view(len(z),self.group,self.s)
        error=((x/(k+.1))@self.mat).view(len(z),self.group,self.s)
        b=torch.cat([mat,error],2)
        a=torch.cat([self.mask.expand(len(z),-1,-1),info[:,None].expand(-1,self.group,-1)],2)
        if self.k:
            b=torch.cat([b,-b],1)
            a=torch.cat([a,a],1)
        f=self.entry(torch.cat([b,a],2))
        for layer in self.layers:f=layer(f)
        y,l,q=self.final(f).chunk(3,2)
        if self.k:
            y1,y2=y.chunk(2,1)
            l1,l2=l.chunk(2,1)
            q1,q2=q.chunk(2,1)
            odd=(y1-y2)*.5
            even=(y1+y2)*.5
            gain=((q1-q2)*.5).tanh()
            if self.variant=="Odd":gain=0.
            if self.variant=="Even":gain=1.
            y=odd+gain*even
            l=(l1+l2)*.5
        return y,l,amp
    def components(self,z):
        y,l,scale=self.features(z)
        if self.variant=="Cosine":y=y@self.dct.T
        idx=self.out.expand(len(z),-1,-1)
        p=y.gather(2,idx)*self.sign[None,:,None]*scale[:,None]
        w=l.gather(2,idx).softmax(1)
        return (p*w).sum(1),p,w
    def forward(self,z):return self.components(z)[0]
