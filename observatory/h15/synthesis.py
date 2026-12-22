"""Estimate odd/even propagation mixtures using innovations of measured traces.

Compress the centered signal, the part not predictable from the other
readings and two oriented residuals to the same feature width. Estimate
their mixture using only evidence from the relevant causal order and its
time reverse. Reconstruct via orientation-specific signed modes. Each
coefficient has both an oriented estimate and a pooled consensus.
"""
from . import innovation,coherence,orbit,laws
from .source import rms
from .operator import register
import torch
from torch import nn
import numpy as np

def maps(plan,g):
    A=[]
    for kind in ("Causal","Reverse","Inward","All"):
        a,_=innovation.increments(plan,g,kind)
        A.append(a)
    return torch.stack(A,0)

class Synthesis(nn.Module):
    def __init__(self,plan,g,group,kind="Joint",h=192,depth=4):
        super().__init__()
        self.kind=kind
        self.group=group
        mat,out,sign=coherence.legs(plan,group)
        self.size=mat.shape[1]
        filters=maps(plan,g).cpu()
        rate=orbit.rates(plan)
        reg=dict(filt=filters.transpose(1,2).flatten(0,1).T,mask=mat.abs().sum(-1),
            mat=mat.view(-1,75).T,sign=sign,out=out,basis=laws.dct(),rate=rate)
        register(self,reg)
        # All directions use a single mixture in the common observation
        # space. This makes cost independent of orbit multiplicity here.
        self.gate=nn.Sequential(nn.Linear(24,64),nn.SiLU(),nn.Linear(64,4*75))
        self.gate[-1].bias.data.zero_()
        self.gate[-1].weight.data.mul_(.2)
        self.entry=nn.Linear(3*self.size+12,h)
        self.layers=nn.ModuleList([coherence.Pool(h,kind!="Solo")for _ in range(depth)])
        self.read=nn.Linear(h,32)
        self.read.weight.data.mul_(.16)
        self.read.bias.data.zero_()

    def evidence(self,z):
        r=rms(z@self.rate)
        a=rms(z[:,:8]-z[:,8:16])
        raw=(z@self.filt).view(len(z),4,75)
        scale=rms(raw)
        residual=raw/(scale+.05)
        low=torch.cat([r,a,scale[:,:,0]],1)
        local=torch.cat([low,.25*low.log()],1)
        stats=torch.cat([local,rms(residual[:,:,:8]).squeeze(-1),
            rms(residual[:,:,8:16]).squeeze(-1),residual.abs().mean(-1)],1)
        weight=self.gate(stats).view(len(z),4,75).softmax(1)
        if self.kind=="Flat":weight=weight*0+.25
        if self.kind=="Empty":residual=residual*0; local=local*0
        if self.kind=="Causal":use=residual[:,0]
        elif self.kind=="Rev":use=residual[:,1]
        else:use=(residual*weight).sum(1)
        return local,r,use,weight

    def components(self,z):
        local,r,signal,_=self.evidence(z)
        n=self.group
        y=torch.stack([z,signal],dim=1)@self.mat
        f=y.view(len(z),2,n,self.size).transpose(1,2).flatten(2)
        t=self.entry(torch.cat([f,self.mask.expand(len(z),-1,-1),local[:,None].expand(-1,n,-1)],2))
        for layer in self.layers:t=layer(t)
        mean,confidence=self.read(t).chunk(2,dim=2)
        if self.kind!="Pixel":mean=mean@self.basis.T
        ids=self.out.expand(len(z),-1,-1)
        v=mean.gather(2,ids)*self.sign[None,:,None]*(r+.002)[:,None].pow(.73)
        prob=confidence.gather(2,ids).softmax(1)
        if self.kind=="Uniform":prob=prob*0+1/n
        return (v*prob).sum(1),v,prob

    def forward(self,z):return self.components(z)[0]
