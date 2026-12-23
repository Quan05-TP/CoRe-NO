"""One set of weights for any acquired subset, including both fixed strategies."""
import numpy as np
import torch
from torch import nn
from ..h15.coherence import Pool
from ..h15.source import rms
from ..h17 import propagation as P
from ..h19.passage import Passage
from .stream import GRID,IDS,N,PLANS,PILOT,BUDGET,Y


def stencil():
    """Value and difference channels with explicit availability."""
    loc=np.array(GRID)
    xy,t=loc[:,:2],loc[:,2]
    pairs=[]
    dx=xy[:,None]-xy[None,:]
    tau=t[:,None]-t[None,:]
    for i in range(N):
        j=np.flatnonzero((dx[i]==0).all(1)&(tau[i]>0))
        j=j[np.argsort(tau[i,j])][:2]
        pairs.extend([(i,b)for b in j])
    # Include the normal derivatives across the two layers of the thermal rim.
    for i in range(N):
        j=np.flatnonzero((abs(dx[i]).sum(1)==1)&(tau[i]==0))
        pairs.extend([(i,b)for b in j if min(*xy[i],*(19-xy[i]))>min(*xy[b],*(19-xy[b]))])
    if len(set(pairs))!=len(pairs):raise ValueError("pair")
    a,b=np.array(pairs).T
    return a,b

def orientations(a,b,g):
    coords=(np.asarray(GRID)[:,:2]*2-19)
    times=np.asarray(GRID)[:,2]
    mats=[np.diag([i,j])for i,j in ((1,1),(-1,1),(1,-1),(-1,-1))]
    if g==8:mats.extend([q[::-1]for q in mats[:4]])
    if len(mats)!=g:raise ValueError(g)
    def ordered(q):
        z=np.column_stack((coords@q.T,times))
        c=list(map(tuple,z))
        return [(u,u)for u in c]+[(c[i],c[j])for i,j in zip(a,b)]
    keys=[ordered(q)for q in mats]
    lookup={p:i for i,p in enumerate(sorted(set(k for row in keys for k in row)))}
    out=np.full((g,len(lookup)),N+len(a))
    for i,row in enumerate(keys):
        out[i,[lookup[k]for k in row]]=np.arange(len(row))
    pos=np.indices((4,4)).reshape(2,-1)*2-3
    mapping=np.stack([((q@pos+3)//2).T@np.array([4,1])for q in mats])
    sign=np.array([q[1].sum()if g==4 else 1 for q in mats])
    return out,mapping,sign

class Masked(nn.Module):
    def __init__(self,kind="direct",g=4,h=144,k=24):
        super().__init__()
        self.kind=kind
        self.g=g
        a,b=stencil()
        lookup,dst,sign=orientations(a,b,g)
        for name,value in (("a",a),("b",b),("indices",lookup.ravel()),("dst",dst)):
            self.register_buffer(name,torch.as_tensor(value,dtype=torch.long))
        self.register_buffer("sign",torch.as_tensor(sign,dtype=torch.float32))
        self.enc=nn.Linear(2*lookup.shape[1]+6,h)
        self.body=nn.Sequential(*[Pool(h,True)for _ in range(4)])
        if kind=="direct":
            self.map=nn.Linear(h,Y)
            self.map.weight.data.mul_(.12)
            self.map.bias.data.zero_()
        elif kind in ("rigid","phase"):
            self.map=PathReadout(h,k,kind)
        else:raise ValueError(kind)

    def forward(self,x,mask):
        # Mask comes in as a bool matrix. Discard missing values *before*
        # any computation, including centering or choosing the output scale.
        m=mask.float()
        z=torch.where(mask,x,0.)
        den=m.sum(1,keepdim=True).clamp_min(1.)
        u=(z-z.sum(1,keepdim=True)/den)*m
        s=(u.square().sum(1,keepdim=True)/den).clamp_min(1.e-16).sqrt()
        q=u/s
        a,b=self.a,self.b
        valid=m[:,a]*m[:,b]
        change=(q[:,a]-q[:,b])*valid
        def rate(v,c):
            return (v.square().sum(1,keepdim=True)/c.sum(1,keepdim=True).clamp_min(1.)).clamp_min(1e-10).sqrt()
        fast=rms(q[:,:8]-q[:,8:16])
        score=rate(change,valid)
        aux=torch.cat((fast,score,valid.mean(1,keepdim=True)),1)
        aux=torch.cat((aux,aux.clamp_min(1.e-6).log()*.22),1)
        empty=torch.zeros_like(s)
        vals=torch.cat((q,change/(.08+score),empty),1)
        present=torch.cat((m,valid,empty),1)
        shape=(len(x),self.g,-1)
        a=vals[:,self.indices].view(*shape)*self.sign[None,:,None]
        b=present[:,self.indices].view(*shape)
        f=torch.cat((a,b,aux[:,None].expand(-1,self.g,-1)),2)
        h=self.body(self.enc(f))
        pred=self.map(h).gather(2,self.dst.expand(len(x),-1,-1))
        return (pred*self.sign[None,:,None]).mean(1)*(fast+.012).pow(.65)*s

class PathReadout(nn.Module):
    """Passage's transported quadratures, specialized to the requested horizon."""
    from ..h19.arrival import Arrival
    factors=Arrival.factors
    field_at=Arrival.field_at
    transport=Passage.transport
    propagation=Passage.propagation

    def __init__(self,h,k,kind):
        super().__init__()
        self.rule="Rigid"if kind=="rigid"else "Fixed"
        self.constant_rate=True
        self.action=None
        self.k=k
        q,f=P.harmonics(k)
        basis=(np.pi/10.*q.T[:,:,None]*(torch.arange(10)+.5)).cos()
        for name,v in (("basis",basis),("omega",f[:,2]),("kappa",f[:,:2]),
                       ("time",torch.tensor([1.5])),("depth",torch.arange(4,8).float())):
            self.register_buffer(name,v)
        self.wave=nn.Linear(h,k*4)
        self.speed=nn.Linear(h,k*4)
        self.incidence=nn.Linear(h,2*k)
        self.step=nn.Parameter(torch.zeros(k,3))
        self.walk=nn.Parameter(.06*torch.sin(torch.arange(k)*2.41))
        for layer,scale in ((self.wave,.21),(self.speed,.25),(self.incidence,.15)):
            layer.bias.data.zero_()
            layer.weight.data.mul_(scale)

    def forward(self,h):
        z=self.field_at(h,self.time,self.depth)
        return z.view(len(h),h.size(1),10,4)[:,:,3:7].flatten(2)
