"""Paired chart models estimating transfer from rotated history windows.

The support coordinates and orientation of the sole landmark are known.
No frame sees the answer or the identity of the equation. Controls can
remove the directed path with exactly the same parameter shapes.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from reach53.aperture_reader import Chord
from reach53.frames import frames,transform
from . import network80 as n,cov79 as cv,mixture81 as data

ARMS=("Chart81","History81","Path81","Even81","Swap81","Shuffled81")
OTHERS=("Attention81","Deep81","GRU81","Fourier81","Ridge81")
W=32
MIN=.006


def table(g):
    p=cv.offsets(g)[0]+.5
    seq=[]
    for r in frames():
        target=p@r
        ok=(target[:,None]==p[None]).all(-1)
        assert all(j==8 for j in np.flatnonzero(~ok.any(1)))
        order=ok.argmax(-1)
        order[8]=8
        assert np.array_equal(np.sort(order),np.arange(97))
        assert np.all(order[:9]<9) and np.all(order[:33]<33)
        seq.append(order)
    order=np.stack(seq)
    b=order[:,81:]-81
    assert np.array_equal(b,transform(cv.l.CORE))
    return order


def unit(x):
    a=n.ctr(x)
    return a/(a.square().mean(-1,True)+MIN**2).sqrt()


def dot(x,y):return (x*y).sum(-1,True)


class History(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in ARMS
        self.name=name
        self.head=Chord("SelfScale")
        # The embeddings see the three channels and unknown scale ratios.
        p=table(4)
        assert np.array_equal(p,table(14))
        self.register_buffer("views",torch.tensor(p))
        self.register_buffer("timeline",torch.tensor((0,3,1,4,2)if name=="Shuffled81"else range(5)))
        active=name!="Chart81"
        directed=name not in ("Even81","History81","Chart81")
        self.register_buffer("flags",torch.tensor([float(active),float(name not in ("Chart81","History81")),
            float(directed),-1. if name=="Swap81"else 1.]))
        # Full history reader. A common contextual head has access to all
        # observations, also for the direction and transfer interventions.
        self.history=nn.Linear(n.HD,96)
        self.context=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Linear(96,64))
        self.query=nn.Linear(n.QD,64)
        self.project=nn.Linear(97,W,bias=False)
        self.match=nn.Linear(33,W,bias=False)
        self.move=nn.Linear(4*W+32,64)
        self.layer=nn.Sequential(nn.Linear(192,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,192))
        self.path=nn.Linear(32,16,bias=False)
        self.gain=nn.Linear(192,2)
        # Keep positions in a fixed order even when time-order features
        # within a window are shuffled by an intervention.
        self.pos=nn.Parameter(torch.randn(1,1,5,96)*.1)

    def signs(self,h,q):
        level=h[...,:97]
        diff=h[...,97:194]
        ratio=(h[...,206:207]-h[...,205:206]-q[:,None,None,76:77]).clamp(-24.,24.).exp()
        m=unit(level+.5*ratio*diff)
        d=unit(diff)
        qm=unit(q[:,:33]+.5*q[:,33:66]*(-q[:,76:77]).clamp(-24.,24.).exp())
        qd=unit(q[:,33:66])
        return m,d,qm,qd

    def terms(self,t):
        h,q=n.unpack(t)
        h=h.index_select(2,self.timeline)
        active,transfer,odd,sign=self.flags.unbind(0)
        # A low-cost history verifier for H53, unchanged across interventions.
        # Supply every level, difference and previous increment as well as
        # relative region offset and exposure. No time pooling across tests.
        h0=self.history(h.abs())
        p=self.context(F.silu(h0+self.pos))
        m,d,x,y=self.signs(h,q)
        idx=self.views.reshape(-1)
        def by(a):
            return a.index_select(-1,idx).unflatten(-1,(8,97))
        u=F.normalize(self.project(by(m)),dim=-1)
        z=F.normalize(self.project(by(d)),dim=-1)
        xi=F.normalize(self.match(x[:,self.views[:,:33]]),dim=-1)[:,None,None]
        eta=F.normalize(self.match(y[:,self.views[:,:33]]),dim=-1)[:,None,None]
        # Orientation-changing components of the conditional moment action.
        # Time exchange antisymmetrizes both same-step and lagged responses.
        def next0(a):
            return torch.cat((a[:,:,1:],a[:,:,:1]*0.),2)
        u1,z1=next0(u),next0(z)
        direct=dot(z,eta)
        a=dot(u,xi)
        b=dot(z,xi)
        wake=z*a-u*b
        drift=z1*direct-z*dot(z1,eta)
        back=u1*a-u*dot(u1,xi)
        co=dot(u,eta)
        origin=z*direct+u*co
        # The last 16 locations are proxy responses at exterior centers.
        out=n.ctr(by(h[...,97:194])[...,81:])
        yr=n.ctr(by(h[...,:97])[...,81:])
        reg=out*direct
        signed=(out*a-yr*b)*sign*odd
        ctx=torch.cat((origin,wake*sign*odd,drift*sign*odd,back*sign*odd,reg,signed),-1)
        key=torch.cat((eta,eta,eta,xi,eta),-1)
        order=self.move((ctx*key*W**.5).mean((1,2)))
        q0=self.query(q.abs())[:,None].expand_as(order)
        h0=p.mean((1,2))[:,None].expand_as(order)
        update=self.layer(torch.cat((q0,h0,order*transfer),-1))
        # The Z2 sign of the field enters only in the signed value path.
        sent=torch.cat((reg,signed),-1).mean((1,2))
        vote=self.path(sent)
        return update*active,vote*transfer*active

    def forward(self,t):
        update,res=self.terms(t[:,:n.FEATURES])
        v=t[:,n.FEATURES:]
        packet=torch.cat((v[:,:76],torch.ones_like(v[:,:1])),1)
        head=self.head
        f,g,delta,j,u=head.charts(packet)
        x=head.raw(f)
        lag=head.edge(delta)
        state=head.even(torch.cat((x.square().log1p(),(x*lag).asinh(),g),-1))
        # Keep field sign equivariance by modulating a signed response with
        # sign-invariant statistics only.
        state=state+update
        for layer in (head.mid,head.end):x,state=layer(x,state,"NoProduct")
        body=head.direct(x)+head.route(lag*(1.+state.tanh()))
        gain=self.gain(state).tanh()
        z=head.back(body+gain[:,:,:1]*n.ctr(res)+gain[:,:,1:]*res.mean(2,True))
        ans=(z*head.back(head.logits(state)).softmax(1)).sum(1)
        dc=ans.mean(1,True)
        result=dc+(ans-dc)*j[:,0].clamp(.04,2.).sqrt()
        return result*(u/v[:,76:77].clamp_min(1.e-12))


class Control(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.net=n.make(name.replace("81","80"))
        self.name=name

    def forward(self,t):
        return self.net(t[:,:n.FEATURES])


def make(name):
    if name in ARMS:return History(name)
    assert name in OTHERS
    return Control(name)
