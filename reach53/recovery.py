"""Fit signed transfer using cross-prediction between opposing exterior cuts.

Products are features, never physical observations. The same structured
maps are reused at all distances. Calibrate risk only from simulated
sources, without fitting preferences on withheld systems.
"""
import torch
from torch import nn
from .frames import Reader,bands
from .operator import dense

NAMES=("Relay","RelayWide","NoExchange","NoAlignment","LocalOnly","SharedGate",
       "StaticGate","ShortRelay","RelayEnergy","NoInformation","RelayLast",
       "RelayUniform","RelayBlind","RelayNoOrder","RelayLinear","RelayMLP",
       "OneWay","RelayPlain")


class Step(nn.Module):
    """An odd, data-dependent transfer map with a shared even state."""
    def __init__(self,d):
        super().__init__()
        self.map=nn.Linear(d,2*d,bias=False)
        self.cell=nn.Sequential(nn.Linear(d*3,d),nn.LayerNorm(d),nn.SiLU())
        self.control=nn.Linear(2*d,2*d)

    def forward(self,x,h,kind):
        a,b=self.map(x).chunk(2,2)
        u=a*b
        v=(b-a)*x
        if kind=="RelayEnergy":u,v=a.square(),b.square()
        elif kind=="RelayPlain":u,v=u*0.,v*0.
        z=self.cell(torch.cat([h,u.asinh(),v.asinh()],2))
        common=z.mean(1,True).expand_as(z)
        if kind=="OneWay":common=common*0.
        p,q=self.control(torch.cat([z,common],2)).tanh().chunk(2,2)
        if kind=="StaticGate":p,q=p*0.+.5,q*0.+.5
        return x+p*a+q*b,h+z


def signature(x):
    """Local coordinates [B,G,9 time features,4 edges,6 sensors]."""
    v=x[...,:4]
    a=x[...,4:]
    d=v[:,:,-1]
    e=v[:,:,-2]
    u=v[:,:,4]
    w=v[:,:,3]
    g=torch.diff(u,dim=-1)
    r=a[:,:,-1]
    k=a[:,:,-2]
    # Compare current and preceding changes on parallel and perpendicular
    # edges. Order matters. Normalize each local correlation separately.
    def pair(x,y):
        return (x*y).mean(-1).asinh()
    y=d.flip(-1)
    f=torch.stack([pair(d,e),pair(d,u),pair(e,w),pair(d,d),pair(e,e),
                   pair(d[...,:-1],e[...,1:]),pair(d[...,1:],e[...,:-1]),
                   pair(g,d[...,1:]+d[...,:-1]),pair(g,g),pair(d,y),
                   pair(r,d[...,1:3]),pair(r,e[...,1:3]),pair(k,d[...,1:3]),
                   pair(k,r),pair(r,r),pair(d,d.roll(2,2).flip(-1))],-1)
    return f.flatten(2)


class Relay(Reader):
    def __init__(self,variant="Relay"):
        super().__init__()
        self.variant=variant
        d=192 if variant!="RelayWide" else 256
        # The chart depends on the direction of extrapolation. There is
        # one consistent comparison order at each near or far pair.
        self.frame=nn.Linear(513,d,bias=False)
        self.line=nn.Linear(9*6,d,bias=False)
        self.init=nn.Sequential(nn.Linear(2*d+79+64,d),nn.LayerNorm(d),nn.SiLU())
        self.one=Step(d)
        self.two=Step(d)
        self.xgate=nn.Linear(d,2*d)
        self.direct=nn.Linear(d,48,bias=False)
        self.from_line=nn.Linear(d,48,bias=False)
        self.vote=nn.Linear(d,48)
        self.risk_head=dense(d+27,128,27)

    def estimate(self,packet,valid=None):
        k=self.variant
        p=self.public
        z,m,code,t,scale=p(packet,valid,k=="RelayLast")
        if k=="RelayNoOrder":
            scale=scale/(t[:,3:4]*4.).exp()[:,:,None]
            t=torch.cat([t[:,:3],t[:,3:]*0.],1)
            mean=z[:,:5].sum(1,True)/m.sum(1,True).clamp_min(1.)
            moment=(((z[:,:5]-mean)*m)**3).sum(1,True).asinh()
            z=torch.cat([mean.expand(-1,5,-1),moment.expand(-1,4,-1)],1)
        v,geom,edge,_=p.orient(z,m,code,t)
        lattice=v.reshape(len(z),8,9,25)[...,:24].reshape(len(z),8,9,4,6)
        rel=signature(lattice)
        if k in ("NoAlignment","RelayPlain"):rel=0.*rel
        if k=="RelayBlind":geom=torch.cat([geom[:,:,:50]*0.,geom[:,:,50:]],2)
        a=self.line(lattice[:,:,:,0].flatten(2))
        x=self.frame(torch.cat([v,edge],2))
        interaction=(x*a).asinh()
        if k=="RelayEnergy":interaction=a.square().log1p()
        h=self.init(torch.cat([x.square().log1p(),interaction,geom,rel],-1))
        x,h=self.one(x,h,k)
        y,e=self.two(x,h,k)
        if k=="ShortRelay":y,e=x+0.*y,h+0.*e
        # Exchange signed features across the four opposing orientations.
        # Opposite pairs under the chosen D4 ordering always differ by 4.
        opposite=a.roll(4,1)
        r,s=self.xgate(e).tanh().chunk(2,2)
        if k in ("NoExchange","RelayPlain"):s=s*0.
        if k=="SharedGate":s=s.mean(1,True).expand_as(s)
        local=a*(1.+r)+s*(opposite-a)
        w=self.direct(y)
        v=self.from_line(local)
        if k=="LocalOnly":w=0.*w
        if k=="RelayLinear":v=0.*v
        u=p.undo(w.view(len(z),8,3,16))
        a=p.undo(v.view_as(u))
        logits=p.undo(self.vote(e).view_as(u))
        if k=="RelayUniform":logits=0.*logits
        confidence=logits.softmax(1)
        if k=="RelayMLP":confidence=torch.ones_like(confidence)/8.
        direct=(u*confidence).sum(1)
        side=(a*confidence).sum(1)
        pred=direct+side
        if k=="NoInformation":return pred,scale,None
        with torch.no_grad():
            err=bands(u+a-pred[:,None],p.unit).mean(1)
            shares=bands(side-direct,p.unit)
            total=bands(pred,p.unit)
            cues=torch.cat([e.mean(1),torch.cat((total,err,shares),2).log1p().flatten(1)],1)
        return pred,scale,self.risk_head(cues).view(len(z),3,3,3)
