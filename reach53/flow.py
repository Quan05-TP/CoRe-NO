"""Conditional continuation of the unknown spatial spectrum.

Predict the local frequency response of each oriented chart from
space/time difference correlations, and factor the extension in an
orthonormal patch basis. The unresolved part need not be estimated.
"""
import torch
from torch import nn
from .frames import split, bands
from .operator import Reach, dense, Update

NAMES=("Flow","LocalFlow","NoTransfer","SharedFlow","Power","RawGate",
       "OddFlow","BlindFlow","NoPhase","NoShrink","FlowLoss","DeepHead",
       "FlowLast","FlowUniform","NoCorrelation")


def correlation(q):
    # [B,8,9,4,6] -> oriented evidence per side. Products preserve
    # propagation signs under a common inversion of the scalar field.
    recent=q[:,:,-1,:,:4]
    previous=q[:,:,-2,:,:4]
    state=q[:,:,4,:,:4]
    older=q[:,:,3,:,:4]
    back=q[:,:,-1,:,4:]
    grad=torch.diff(state,dim=-1)
    velocity=recent+previous
    def cos(a,b):
        v=(a*b).sum(-1)
        return v/((a.square().sum(-1)+.025)*(b.square().sum(-1)+.025)).sqrt()
    def power(a):
        return a.square().mean(-1).log1p()
    return torch.stack([cos(recent,previous), cos(recent,state), cos(older,recent),
                        cos(grad,velocity[...,:3]+velocity[...,1:]),
                        cos(recent[...,1:3],back),
                        cos(recent[...,:-1],previous[...,1:]),
                        cos(recent[...,1:],previous[...,:-1]),
                        cos(recent[...,1:3],torch.diff(grad,dim=-1)),
                        cos(recent,torch.flip(recent,[-1])),
                        cos(previous[...,1:3],back),
                        power(recent),power(previous),power(back),power(grad),
                        power(torch.diff(grad,dim=-1)),power(torch.diff(recent,dim=-1))],-1)


class Flow(Reach):
    def __init__(self, variant="Flow", d=192):
        super().__init__("SingleHead",d)
        self.variant=variant
        self.kind="EnergyOnly" if variant=="Power" else "SingleHead"
        self.third=Update(d)
        self.kernel=nn.Linear(4*16,d,bias=False)
        self.time=nn.Linear(9*4*6,d,bias=False)
        self.mod=dense(d+79,128,d*2)
        self.pool=dense(d,96,48)
        self.passband=dense(2*d+4,128,3*16)
        self.confidence=dense(2*d+27,160,27)
        del self.error
        del self.score

    def estimate(self,packet,valid=None):
        p=self.public
        v=self.variant
        z,m,code,t,scale=p(packet,valid,v=="FlowLast")
        sig,meta,edge,line=p.orient(z,m,code,t)
        raw=sig.reshape(len(z),8,9,25)[...,:24].reshape(len(z),8,9,4,6)
        info=correlation(raw)
        if v in ("NoCorrelation","DeepHead"):
            info=0.*info
        elif v=="NoPhase":
            info=torch.cat((info[...,:10]*0.,info[...,10:]),-1)
        # Map a shared signed feature to a distance-conditioned extension.
        geom=meta
        if v=="BlindFlow":geom=torch.cat((meta[:,:,:50]*0.,meta[:,:,50:]),-1)
        x=self.raw(torch.cat((sig,edge),-1))
        a=self.line(line)
        prod=a.square().log1p() if v=="Power" else (x*a).asinh()
        h=self.state(torch.cat([x.square().log1p(),prod,geom],-1))
        h=h+self.kernel(info.flatten(2))
        x1,h1=self.first(x,h,self.kind)
        x2,h2=self.second(x1,h1,self.kind)
        x3,h3=self.third(x2,h2,self.kind)
        if v=="LocalFlow":
            x3=x2+0.*x3
            h3=h2+0.*h3
        # A prior difference can agree in sign along the lateral axis
        # while the evolution has shifted by one or several sensors.
        warp=self.time(raw.flatten(2))
        gain,bias=self.mod(torch.cat([h3,geom],-1)).chunk(2,-1)
        transferred=warp*gain.tanh()+a*(1.+bias.tanh())
        if v in ("NoTransfer","DeepHead"):
            transferred=a*(1.+h3.tanh())+0.*transferred
        if v=="OddFlow":transferred=transferred*0.
        y=self.free(x3)+self.local(transferred)
        charts=p.undo(y.reshape(len(z),8,3,16))
        logit=p.undo(self.pool(h3).reshape_as(charts))
        if v=="FlowUniform":logit=logit*0.
        direct=(logit.softmax(1)*charts).sum(1)
        pooled=torch.cat([h3.mean(1),h3.square().mean(1).log1p()],-1)
        coeff=self.passband(torch.cat([pooled,t],1)).view(len(z),3,16)
        if v=="SharedFlow":
            coeff=coeff.mean(-1,True).expand_as(coeff)
        if v in ("DeepHead","NoShrink"):
            coeff=coeff*0.
        # Coefficients switch between attenuation, pass-through and
        # amplification. Zero is the identity in the projected basis.
        if v=="RawGate":y=direct*(1.+coeff.tanh())
        else:
            basis=direct@p.unit
            y=(basis*(1.+coeff.tanh()))@p.unit.T
        with torch.no_grad():
            spread=bands(charts-y[:,None],p.unit).mean(1)
            features=torch.cat([pooled,spread.log1p().flatten(1),bands(y,p.unit).log1p().flatten(1),
                                bands(direct-y,p.unit).log1p().flatten(1)],-1)
        return y,scale,self.confidence(features).view(len(z),3,3,3)
