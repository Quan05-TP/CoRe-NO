"""Compose short spatial steps by resolving long-baseline phase aliases.

The long baseline fixes the finite set of possible plane-wave roots.
Use opposite one-cell displacements to weight these roots, retaining
their disagreement for the decoder. This is a feature, not a claim
of unique continuation in a general flow.
"""
import math
import torch
from torch import nn
from design43 import continuum as U,paths as P,aperture as A,designs as D,junction as J


def conjugate(z):
    a,b=z.chunk(2,-1)
    return torch.cat([a,-b],-1)


def roots():
    angle=torch.arange(11,dtype=torch.float64)*2.*math.pi/11.
    return torch.stack([angle.cos(),angle.sin(),(5.*angle).cos(),(5.*angle).sin()])


def resolve(u,v,gap,grid,local=9.,prior=0.):
    # u and v point in the same spatial direction. Here the gap is
    # 11 lattice steps. The short observations can be noisy.
    a,b=gap.chunk(2,-1)
    omega=torch.atan2(b,a)/11.
    p,q=omega.cos(),omega.sin()
    c,d=(omega*5.).cos(),(omega*5.).sin()
    real,imag,r5,i5=grid.unbind(0)
    x,y=(u+v).chunk(2,-1)
    xx=x*local+prior
    yy=y*local
    # Multiply by the conjugate of the principal eleventh root.
    logits=(xx*p+yy*q)[...,None]*real+(yy*p-xx*q)[...,None]*imag
    prob=logits.softmax(-1)
    rx=(prob*r5).sum(-1)
    ry=(prob*i5).sum(-1)
    m5=torch.cat([c*rx-d*ry,c*ry+d*rx],-1)
    return m5


def moment(z):
    a,b=z.chunk(2,-1)
    return a.square()+b.square()


def product(u,v):return P.multiply(u,conjugate(v)).chunk(2,-1)[0]


def kernel(v,mode,rot,grid,precision):
    inner,left,right,outer=v.chunk(4,-1)
    u,grow=P.forward_phase(inner,left)
    back,fade=P.forward_phase(outer,right)
    far=conjugate(back)
    gap,diff=P.forward_phase(left,right)
    pair=P.multiply(u,back)
    # Condition concentration on sign-invariant observable contrasts.
    # A conditional model with no privileged labels.
    local=9.
    prior=0.
    if mode=="Vague":local=2.
    if mode=="Sharp":local=42.
    if mode=="OneEnd":far=u
    if mode=="Diffuse":local=0.
    if precision is not None:
        a,b=pair.chunk(2,-1)
        x=torch.cat([a,b.abs(),moment(gap),grow.abs(),fade.abs(),
                     diff.abs(),moment(u),moment(back)],-1)
        h1,h2=precision(x).chunk(2,-1)
        local=.2+28.*(h1-.75).sigmoid()
        prior=22.*(h2-2.).sigmoid()
    z=resolve(u,far,gap,grid,local,prior)
    # The long observation is itself unreliable near a zero.
    support=moment(gap)
    if mode=="Blind":support=support*0.
    def beyond(obs,k):
        e=moment(obs)
        amp=(e+.05).rsqrt()*support
        scale=torch.cat([amp,amp],-1)
        return P.multiply(P.multiply(obs*scale,k),rot)
    ex=beyond(left,z)
    ey=beyond(right,conjugate(z))
    # Keep both signs of the inferred odd-order statistics, as well as
    # uncertainty which affects modulation even when phases cancel.
    contrast=torch.cat([u,pair,back,P.multiply(z,conjugate(z)),gap,
                        .35*grow,.35*fade,.35*diff],-1)
    return contrast,torch.cat([ex,ey],-1)


class Field(U.Field):
    def __init__(self,bank,width,rank,mode):
        super().__init__(bank,width,rank,mode)
        self.register_buffer("grid",roots().float())
        self.precision=None
        if mode=="AdaptiveRoot":
            self.precision=nn.Sequential(nn.Linear(320,128),nn.SiLU(),nn.Linear(128,80))

    def forward(self,x,extra,actions):
        f,_,sign,unit=self.enc(x)
        ev,z=P.H.O.lift(f,self.moments,self.kind)
        scale=A.rms(x-x.mean(1,keepdim=True))
        # Include the actual measured values when choosing units.
        # This bounds the case of a first arrival in the new stencil.
        shock=A.rms(extra[:,0])
        norm=scale+.38*shock
        rate=unit+.115*shock
        v=D.ratios(extra,rate,norm)
        edge,side=P.H.evidence(v[:,:,8:16])
        hid,src=self.spatial(torch.cat([v,edge],-1)).split([2*self.width,2*self.rank],-1)
        r,l=(self.obs(z)+.83*hid).chunk(2,-1)
        wave=f[...,84:168]
        path,ex=kernel(wave@self.transforms,self.mode,self.advance,self.grid,self.precision)
        spectrum=(wave@self.patch).reshape(len(wave),4,4,12)@self.planes
        phase=P.H.C.contrasts(spectrum,self.pairs)
        motion=P.H.jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        which=actions[:,None].expand(-1,4,-1).to(f)
        signed,drift=U.flow((f[...,:84]@self.derivative)*(scale/norm)[:,None],
                          v[...,:8],which,self.mode)
        delta=self.phase(torch.cat([phase,.49*motion,.70*side,which],-1))
        h=self.trunk(self.scale(ev)+1.56*r.tanh()*l.tanh()+.80*delta+
                     .68*self.witness(path)+.46*self.drift(drift))
        c,b=(self.source(z)+.96*src+.52*self.companion(signed)).chunk(2,-1)
        a,d,j=self.poles(h).chunk(3,-1)
        mid=c*(a+.24)
        thru=mid+.54*d*self.route(mid)
        end=thru+.38*self.cross(thru)*a
        out=self.response(end)@self.basis.T+.58*self.loose((j+.17)*b)
        act=out.gather(2,self.inverse[None].expand(len(h),-1,-1))*sign
        phase=P.multiply(c,d)
        flux=self.flow(torch.cat([phase,mid],-1))
        guided=self.pulse(self.incoming(ex)*(.25+self.tune(h)))
        flux=flux+.82*guided
        flux=flux.gather(2,self.restore[None].expand(len(h),-1,-1))*sign
        parts=(act+.34*flux)*rate[:,None]
        return parts.mean(1),parts,h.mean(1)


class Reader(J.Model):
    def __init__(self,bank,key="Alias",width=288,rank=320,fixed=None):
        nn.Module.__init__(self)
        self.sensor=D.Sensor()
        self.kind=key
        self.fixed=fixed
        self.paired=16
        self.learn=.72
        self.channel=Field(bank,width,rank,key)
        self.policy=J.Signals(self.sensor.enc)
        self.risk=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,2))
        self.balanced=True
