"""Spatial group and scalar-sign uncertainty from observed temporal traces.

Share one predictor across signed and unsigned orientations. The first eight
orientations preserve the scalar under all square isometries. The other four
preserve the scalar under horizontal reflection, and flip it under vertical
reflection. Pool the two forecasts conditional on the observed state.
"""
import numpy as np
import torch
from torch import nn
from . import reader,stream as S
from ..h15.source import rms
from ..h15.coherence import Pool

def targets(a,b):
    x,m,_=reader.orientations(a,b,8)
    take=np.r_[np.arange(8),np.arange(4)]
    return x[take],m[take],np.r_[np.ones(8),1.,1.,-1.,-1.]

class Joint(nn.Module):
    def __init__(self,kind,g=12,h=144,k=24):
        super().__init__()
        if g!=12:raise ValueError("two transformation groups")
        front,tail=kind.split("-")
        self.kind=kind
        self.g=g
        self.front=front
        self.tail=tail
        a,b=reader.stencil()
        lookup,dst,sign=targets(a,b)
        p=np.asarray(S.GRID)
        lags=-p[:,2]
        # Normalize differences taken over the same interval together.
        lag=lags[b]-lags[a]
        u=np.unique(lag)
        cat=np.eye(len(u))[np.searchsorted(u,lag)]
        for nm,t in (("a",a),("b",b),("indices",lookup.ravel()),("dst",dst)):
            self.register_buffer(nm,torch.as_tensor(t,dtype=torch.long))
        for nm,t in (("sign",sign),("cat",cat)):
            self.register_buffer(nm,torch.as_tensor(t,dtype=torch.float32))
        self.aux=3*len(u)+7
        self.enc=nn.Linear(2*lookup.shape[1]+self.aux,h)
        self.body=nn.ModuleList(Pool(h,True)for _ in range(4))
        if tail=="direct":
            self.map=nn.Linear(h,S.Y)
            self.map.weight.data.mul_(.12)
            self.map.bias.data.zero_()
        elif tail in ("phase","rigid"):
            self.map=reader.PathReadout(h,k,tail)
        else:raise ValueError(tail)
        self.gate=nn.Sequential(nn.Linear(self.aux+2*h,64),nn.SiLU(),nn.Linear(64,1))
        self.action=None

    def encode(self,x,mask):
        m=mask.float()
        z=torch.where(mask,x,0.)
        den=m.sum(1,keepdim=True).clamp_min(1.)
        mean=z.sum(1,keepdim=True)/den
        u=(z-mean)*m
        s=(u.square().sum(1,keepdim=True)/den).clamp_min(1.e-16).sqrt()
        q=u/s
        a,b=self.a,self.b
        valid=m[:,a]*m[:,b]
        d=(q[:,a]-q[:,b])*valid
        fast=rms(q[:,:8]-q[:,8:16])
        count=valid@self.cat
        scale=((d.square()@self.cat)/count.clamp_min(1.)).clamp_min(1.e-10).sqrt()
        level=torch.cat([scale,fast],1)
        # Context summary is the only feature that can use the origin.
        base=torch.asinh(mean/s)
        v=q[:,:8]-q[:,8:16]
        line=.5*(q[:,:8]+q[:,8:16])
        corr=(line*v).mean(1,keepdim=True)/(fast*rms(line)+1.e-6)
        aux=torch.cat([level,.22*level.log(),.2*torch.log1p(count),
                      rms(v[:,:4]),rms(v[:,4:]),corr,q.abs().mean(1,keepdim=True),
                      .44*base if self.front=="absolute"else 0.*base],1)
        empty=torch.zeros_like(s)
        score=(d.square().sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp_min(1.)).sqrt()
        amp=.08+score if self.front=="common"else .001+scale@self.cat.T
        vals=torch.cat((q,d/amp,empty),1)
        present=torch.cat((m,valid,empty),1)
        shape=(len(x),self.g,-1)
        a=vals[:,self.indices].view(*shape)*self.sign[None,:,None]
        b=present[:,self.indices].view(*shape)
        f=torch.cat((a,b,aux[:,None].expand(-1,self.g,-1)),2)
        h=self.enc(f)
        for layer in self.body:
            # The context changes a priori symmetries. Within each orbit
            # use a separate group mean and exactly the same transformations.
            h=torch.cat((layer(h[:,:8]),layer(h[:,8:])),1)
        logit=self.gate(torch.cat((aux,h[:,:8].mean(1),h[:,8:].mean(1)),1))
        p=logit.sigmoid()
        if self.front=="equal"or self.action=="equal":p=p*0.+.5
        if self.action=="left":p=p*0.
        if self.action=="right":p=p*0.+1.
        # A slowly varying scalar can be dominated by its conductive profile.
        mult=(fast+.012).pow(.65)
        if self.front in ("pace","absolute","equal","common"):
            mult=mult*(fast/(fast+.07)).clamp_min(1.e-5).pow(.62)
        return h,p,s*mult

    def components(self,x,mask):
        h,p,amp=self.encode(x,mask)
        pred=self.map(h).gather(2,self.dst.expand(len(x),-1,-1))
        y=pred*self.sign[None,:,None]
        return y[:,:8].mean(1)*amp,y[:,8:].mean(1)*amp,p

    def forward(self,x,mask):
        a,b,p=self.components(x,mask)
        return a+p*(b-a)
