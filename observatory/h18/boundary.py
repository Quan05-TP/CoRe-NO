"""Infer how much of the observed rim error can travel to hidden depths.

A receiver at distance zero and a receiver five cells in use the same
latent displacement and quadrature. The last pair of measured frames
tests the exterior trace of this displacement. A regularized projection
updates initial phases, then every future or past estimate is obtained
by the *same* latent time evolution. No hidden value enters the update.
"""
import math
import torch
import numpy as np
from torch import nn
from ..h15 import operator,reader
from ..h15.source import rms
from ..h17 import propagation
from . import aperture,advance as A


def order(g):
    transforms=[np.diag([a,b])for a,b in ((1,1),(-1,1),(1,-1),(-1,-1))]
    if g==8:transforms+=[r[::-1]for r in transforms[:4]]
    xy=np.indices((12,12)).reshape(2,-1)*2-11
    idx=np.stack([((t@xy+11)//2).T@np.array([12,1])for t in transforms])
    return torch.tensor(idx).long()


def stations(plan,g):
    # Keep one contiguous ring only. The outer observations at distance
    # -1 enter the encoder without an equality constraint.
    hit={tuple(row):i for i,row in enumerate(plan)}
    values=[]
    sites=[]
    for i,(x,y,t)in enumerate(plan):
        if t!=0 or max(abs(x-9.5),abs(y-9.5))!=5.5 or (x,y,-1)not in hit:continue
        v=np.zeros(len(plan))
        v[i]=1.
        v[hit[(x,y,-1)]]=-1.
        values.append(v)
        sites.append((x-4)*12+(y-4))
    ring=order(g)[:,sites]
    core=torch.arange(144).reshape(12,12)[1:-1,1:-1].flatten()
    assert torch.equal(order(g)[:,core],core[propagation.mapping(g)[:,:100]])
    return torch.from_numpy(np.stack(values).T).float(),ring,core


def gain(gram,identity,delta,iterations=5):
    """Apply a fixed polynomial to the regularized Gram.

    X0 = I / tr(G + delta I) uses only a positive bound on the norm.
    Newton-Schulz doubles the residual exponent each step. The composed
    transfer has eigenvalues bounded by one in exact arithmetic.
    """
    B=gram+delta*identity
    x=identity/(B*identity).sum().clamp_min(1.e-6)
    for _ in range(iterations):
        x=x@(2.*identity-B@x)
    return x


class Port(A.Channel):
    def __init__(self,h,k,kind,plan,g):
        super().__init__(h,k,kind)
        m,j,ids=stations(plan,g)
        operator.register(self,dict(delta=m,ring=j,core=ids,
                    identity=torch.eye(m.shape[1]),depth=torch.arange(12).float()))
        self.lip=nn.Parameter(self.space.detach()[:,:,[0,9]].clone())
        self.feedback=nn.Linear(h,1)
        self.feedback.bias.data.fill_(-.46)
        self.feedback.weight.data.mul_(.12)
        self.ridge=nn.Parameter(torch.tensor(-2.55))

    def table(self):
        # Normal attenuating evolution and two exchanging transverse modes.
        q=self.freq+.77*self.drift.tanh()
        r=self.angle
        if self.kind=="Separate":r=r*0.
        d=self.depth
        if self.kind=="Flat":d=d*0.+1.
        if self.kind=="Scramble":
            d=torch.cat([d[:1],self.shuffle,d[-1:]])
        ph=A.unit(q[...,None]*d)
        decay=.16*nn.functional.softplus(self.decay)[...,None]
        z=ph*torch.exp(-decay*d)[...,None]
        u,v=torch.cat([self.lip[:,:,:1],self.space,self.lip[:,:,1:]],-1).unbind(1)
        c,s=r.cos()[:,None],r.sin()[:,None]
        data=torch.stack([u*c+v*s,v*c-u*s],1)
        x,y=(data[:,:,:,None,None]*z[:,:,None]).unbind(1)
        c,s=(a[...,None,None]for a in (c,s))
        f=torch.stack([x*c-y*s,x*s+y*c],1)
        w=torch.stack([f[...,0],-f[...,1]],2).flatten(0,2).flatten(1)
        return w/math.sqrt(self.k)

    def adjust(self,h,scale,z,sign,return_info=False):
        a,t,w=self.state(h)
        b,g=h.shape[:2]
        table=self.table()
        ring=table[:,self.ring].permute(1,0,2)*sign[:,None,None]
        metric=(ring.mT@ring).mean(0)
        lam=.002+nn.functional.softplus(self.ridge)
        inv=gain(metric,self.identity,lam)
        op=ring@inv
        current=(a.flatten(2).transpose(0,1)@ring).mean(0)
        measured=(z@self.delta)/scale[:,0].clamp_min(.0002)
        residual=measured-current
        if self.kind=="Reverse":residual=-residual
        if self.kind=="Shuffle":residual=residual.roll(1,-1)
        step=(residual@op.mT).transpose(0,1).reshape_as(a)
        rho=self.feedback(h.mean(1)).sigmoid()
        if self.kind=="Off":rho=rho*0.
        if self.kind=="Exact":rho=rho*0.+1.
        out=a+rho[:,:,None,None,None]*step
        if return_info:
            updated=(out.flatten(2).transpose(0,1)@ring).mean(0)
            return measured,current,updated,rho
        return (out,t,w),table[:,self.core]

    def forward(self,h,scale,z,sign,count):
        st,table=self.adjust(h,scale,z,sign)
        q=A.shift(st[0],st[1],2.*st[2])
        final=q.flatten(2)@table
        if not count:return final,None
        a=self.transport(tuple(w[-count:]for w in st),self.grid[:-1])@table
        return final,torch.cat((a,final[-count:,:,None]),2).flatten(2)


class Rim(aperture.Aperture):
    def __init__(self,name,kind,data,h=192,k=48):
        super().__init__(name,data,kind,h,k)
        self.advance=Port(h,k,kind,reader.geometry(name),self.g)
    def encode(self,z):
        h,s=super().encode(z)
        return (z,h),s
    def decode(self,state,scale,count=0):
        z,h=state
        centers,all_fields=self.advance(h,scale,z,self.sign,count)
        signed=scale*self.sign[None,:,None]
        parts=centers[:,:,self.central-400].gather(2,self.output.expand(len(z),-1,-1))*signed
        f=None
        if count:
            f=(all_fields.gather(2,self.order.expand(count,-1,-1))*signed[-count:]).mean(1)
        return parts.mean(1),parts,f
    def trace(self,z):
        (_,h),s=self.encode(z)
        observed,prior,post,rho=self.advance.adjust(h,s,z,self.sign,return_info=True)
        return observed*s[:,0],prior*s[:,0],post*s[:,0],rho
def build(name,kind,data):return Rim(name,kind,data)
