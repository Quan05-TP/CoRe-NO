"""Compose a family of candidate continuation operators between opposing walls.

A phase translation estimated on a visible cell must also explain
the observed jump across the gap. For slow motions include a
low-wavenumber continuation from horizontal and vertical boundary
derivatives. Hidden values are never used to estimate these features.
"""
import torch
from torch import nn
from inverse29.generators import grid
from . import paths as P, junction as J,designs as D,aperture as A


def jet():
    # Known orthogonal sides are at x=+/-5.5. The four extra values
    # along the normal are at +/-6.5. The center of the opposite
    # side can constrain the derivative in the smooth regime.
    ix={tuple(v):j for j,v in enumerate(grid("Thermal1Now")[:75])}
    e=torch.eye(84)
    op=[]
    for s in (-1,1):
        for y in (-.5,.5):
            gap=e[ix[-s*5.5,y,0]]-e[ix[s*5.5,y,0]]
            lat=e[ix[s*5.5,-y,0]]-e[ix[s*5.5,y,0]]
            dt=e[ix[s*5.5,y,0]]-e[ix[s*5.5,y,-1]]
            op.extend((gap/11.,lat,dt))
    return torch.stack(op,1)


def detail(v):
    a,b,c,d=v.unbind(-1)
    return torch.stack([a+b+c+d,a-b+c-d,a+b-c-d,a-b-c+d],-1)*.5


def flow(observed,others,mask,mode):
    # Inward slope u and horizontal first difference t from both
    # walls. Presence of a neighbor is a known design variable.
    g,l,h=observed.reshape(*observed.shape[:2],4,3).unbind(-1)
    a,b=others.chunk(2,-1)
    m,n=mask.chunk(2,-1)
    a=-a*m
    b=-b*n
    # With a quadratic extrapolant, the first derivative is
    # (b+l)/2 and the second is l-b, along the local inward axis.
    d=(b+l)*.5
    w=l-b
    # An exterior cubic Hermite continuation along the missing
    # interval is determined by two levels and two gradients.
    opposite=-a.roll(2,2)
    mid=5.5*g+1.375*(a-opposite)
    residual=(g-.5*(a+opposite))*m
    # Compare the short normal jet with the opposite one, and with
    # average spatial transport over the eleven-cell interval.
    slope=g-m*(g-a)
    fields=torch.cat([detail(v)for v in (a,b,g,h,l,d,w,mid,residual,slope)],-1)
    e=fields.square().unflatten(-1,(10,4)).mean(-1)
    norm=(.0001+e).sqrt()
    z=(fields.unflatten(-1,(10,4))/norm[...,None]).flatten(2)
    # Multi-scale products have no sign or unit convention.
    scale=norm.log()
    pred=(slope*d)/(slope.square()+d.square()+.0004)
    drift=-(h*slope)/(.0004+slope.square()+d.square()+h.square())
    advection=-(h*d)/(.0004+slope.square()+d.square()+h.square())
    power=h.square()/(.0004+slope.square()+d.square()+h.square())
    jump=residual.square()/(.0004+g.square()+a.square()+opposite.square())
    even=torch.cat([scale,pred,drift,advection,power,jump],-1)
    if mode=="NoJet":z=z*0.;even=even*0.
    return z,even


def kernel(v,kind,rot):
    inner,left,right,outer=v.chunk(4,-1)
    unit,grow=P.forward_phase(inner,left)
    back,fade=P.forward_phase(outer,right)
    gap,diff=P.forward_phase(left,right)
    def conj(v):
        a,b=v.chunk(2,-1)
        return torch.cat([a,-b],-1)
    def product(v):return P.multiply(v,v)
    def coherence(u,g,obs):
        if kind=="Backward":u=conj(u)
        u2=product(u)
        u5=P.multiply(product(u2),u)
        u11=P.multiply(product(u5),u)
        e=P.multiply(conj(g),u11)
        scale=(.05+sum(w.square() for w in obs.chunk(2,-1))).rsqrt()
        # Smoothly attenuate a continuation contradicted by the long path.
        weight=.48+.44*e.chunk(2,-1)[0]
        if kind=="NoLong":weight=weight*0.+.48;e=e*0.
        if kind=="NoNear":u5=u5*0.;u=u*0.;e=e*0.
        h=obs*torch.cat([scale*weight,scale*weight],-1)
        out=P.multiply(P.multiply(h,u5),rot)
        return u,e,out
    a,b,p=coherence(unit,gap,left)
    c,d,q=coherence(back,conj(gap),right)
    if kind=="NoLong":gap=gap*0.
    if kind=="NoPhaseJet":p,q=p*0.,q*0.
    return torch.cat([a,b,c,d,gap,.35*grow,.35*fade,.35*diff],-1),torch.cat([p,q],-1)


class Field(P.Paths):
    def __init__(self,bank,width,rank,mode):
        super().__init__(bank,width,rank,mode)
        self.register_buffer("derivative",jet())
        self.companion=nn.Linear(40,2*rank,bias=False)
        self.drift=nn.Linear(30,width,bias=False)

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
        path,ex=kernel(wave@self.transforms,self.mode,self.advance)
        spectrum=(wave@self.patch).reshape(len(wave),4,4,12)@self.planes
        phase=P.H.C.contrasts(spectrum,self.pairs)
        motion=P.H.jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        which=actions[:,None].expand(-1,4,-1).to(f)
        signed,drift=flow((f[...,:84]@self.derivative)*(scale/norm)[:,None],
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
    def __init__(self,bank,key="Coupling",width=288,rank=320,fixed=None):
        nn.Module.__init__(self)
        self.sensor=D.Sensor()
        self.kind=key
        self.fixed=fixed
        self.paired=16
        self.learn=.90 if key=="Focused"else .72
        self.channel=Field(bank,width,rank,key)
        self.policy=J.Signals(self.sensor.enc)
        self.risk=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,2))
        self.balanced=True
