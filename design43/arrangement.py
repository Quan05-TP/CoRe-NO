"""Exchange a complete temporal stencil for contemporaneous spatial detail.

In each layout obtain four current readings in each of two batches.
No learned policy sees the catalog of actual values. A single fixed
layout can be evaluated by a separately trained specialist. These are
development diagnostics of information, not independent test results.
"""
import numpy as np
import torch
from torch import nn
from . import aperture as A,prolong as P,reference as V,pilot as J,transport as T


def layouts():
    _,p,c,_=A.layout()
    ids={tuple(t[:2]):i for i,t in enumerate(c)}
    pick=lambda v:[ids[k]for k in v]
    far=pick([(i,j)for i in (4,15)for j in (8,11)])
    near=pick([(i,j)for i in (3,16)for j in (9,10)])
    edges=pick([(i,j)for i in (7,12)for j in (4,15)])
    out=pick([(i,j)for i in (8,11)for j in (2,17)])
    inner=[0,1,2,7]
    missing=[3,4,5,6]
    first=[3,5,0,1]
    end=[2,7,4,6]
    original=inner+missing
    plans=[original,first+near,first+far,first+edges,first+out,
           end+near,end+far,end+edges,end+out,
           near+far,edges+far,edges+out,out+near,edges+near,out+far,
           inner+near,inner+far,inner+edges,inner+out,missing+near,
           missing+far,missing+edges,missing+out]
    assert all(len(set(a))==8 for a in plans)
    assert all(p[i,2]<=0 for i in range(67))
    assert {v for v in original}==set(range(8))
    return np.array(plans)


def representations():
    _,p,c,_=A.layout()
    coords=np.r_[p,c]
    plans=layouts()
    # Every added reading is used as a known coordinate, with its own
    # temporal or spatial reference. Restore the four external faces
    # in a common spatial frame even when a time stencil is incomplete.
    residual=np.zeros((len(plans),75,288),np.float32)
    one=np.zeros((len(plans),8,8),np.float32)
    for t,row in enumerate(plans):
        take=np.r_[np.arange(67),row+67]
        index={tuple(coords[j]):i for i,j in enumerate(take)}
        assert len(index)==75
        for j,w in enumerate(row):
            i,k,_=c[w]
            if w<8:
                one[t,j,w]=1
            else:
                dd=((coords[take,:2]-c[w,:2])**2).sum(1)
                dd[coords[take,2]!=0]=500
                dd[j+67]=600
                ref=int(dd.argmin())
                residual[t,j+67,w]=1
                residual[t,ref,w]=-1
    return one,residual


def complete(prefix,readings,stencil,extend):
    return extend+((readings[:,None]-extend[:,:,None]).transpose(1,2)*stencil).sum(1)


def examples(bank,j):
    v=torch.tensor(layouts()[j],device=bank.device,dtype=torch.long)
    return bank.index_select(1,67+v)


def train_sample(bank,j,lag,kind):
    x=bank[:,:67]
    f=P.fill(x,lag.to(x.device),kind)
    stencil=torch.as_tensor(representations()[0][j],device=x.device)
    z=complete(x,examples(bank,j),stencil,f)
    return V.bank(torch.cat([x,z],1))


class Specialist(nn.Module):
    def __init__(self,train,j=0,key="OrderHybrid",off=False):
        super().__init__()
        from span41 import pilot
        self.j=j
        self.kind=f"{key}At{j}"+("Null"if off else "")
        self.off=off
        self.enc=A.Encode()
        lag=P.extrapolate()
        self.register_buffer("lag",lag)
        self.register_buffer("plan",torch.as_tensor(layouts()[j],dtype=torch.long))
        one,r=representations()
        self.register_buffer("known",torch.as_tensor(one[j]))
        ix=np.flatnonzero(r[j].any(0))
        self.register_buffer("contrast",torch.as_tensor(r[j][:,ix]))
        self.reader,_=pilot.create(key,train_sample(train,j,lag,key)if train is not None else None)
        if len(ix):
            self.reader.obs=nn.Linear(404+len(ix)*3,self.reader.obs.out_features,bias=False)
            self.reader.source=nn.Linear(404+len(ix)*3,self.reader.source.out_features,bias=False)

    def forward(self,x,v):
        op=self.reader
        f=P.fill(x,self.lag,self.kind)
        z=complete(x,v,self.known,f)
        old=torch.cat([x,z],1).index_select(1,self.enc.back)
        if self.j==0:
            return op(old)[0].index_select(1,op.core)/40.
        a,_,sign,t=op.enc(old)
        ev,u=P.O.lift(a,op.moments,op.kind)
        # Four canonical views receive the spatial contrasts as a
        # separate bank. These additional channels are in the lab frame.
        d=(torch.cat([x,v],1)-x[:,:1])@self.contrast
        amp=A.rms(old-old.mean(1,keepdim=True))
        q=torch.cat([d/amp,d/(A.rms(d)+.004*amp),
                     (d/(t+.01*amp)).clamp(-4,4)*.44],1)
        if self.off:q=q*0.
        u=torch.cat([u,q[:,None].expand(-1,4,-1)],-1)
        r,l=op.obs(u).chunk(2,-1)
        h=op.trunk(op.scale(ev)+1.56*r.tanh()*l.tanh())
        c,b=op.source(u).chunk(2,-1)
        a,d,j=op.poles(h).chunk(3,-1)
        init=c*(a+.24)
        mid=init+.54*d*op.route(init)
        final=mid+.38*op.cross(mid)*a
        strip=op.response(final)@op.basis.T+.58*op.loose((j+.17)*b)
        out=(strip.gather(2,op.enc.undo[None].expand(len(h),-1,-1))*sign).mean(1)
        return out.index_select(1,op.core)*t

    def loss(self,x,picks):
        p=self(x[:,:67],x.index_select(1,self.plan+67))
        a=self.enc(x[:,:67])[2]
        y=x[:,355:]
        den=.65*a+.35*(.12*a.square()+y.square().mean(1,keepdim=True)).sqrt()
        return ((p-y).square().mean(-1,keepdim=True)+(.004*a).square()).sqrt().div(den).mean()

    @torch.no_grad()
    def validate(self,x,m):
        self.eval()
        a=torch.as_tensor(x[:,:355],device=self.plan.device)
        ask=T.Queries(a[:,67:])
        val=torch.cat([ask.ask(j.expand(len(x)))for j in self.plan.unbind()],1)
        ask.design()
        out=torch.cat([self(u,v)for u,v in zip(a[:,:67].split(512),val.split(512))])
        assert torch.isfinite(out).all()
        print(self.kind,J.summary(x[:,355:],out.cpu().numpy(),m).round(6),flush=True)
        if self.j and not self.off:
            self.off=True
            miss=torch.cat([self(u,v)for u,v in zip(a[:,:67].split(512),val.split(512))])
            self.off=False
            print(self.kind+"Masked",J.summary(x[:,355:],miss.cpu().numpy(),m).round(6),flush=True)
        self.train()
