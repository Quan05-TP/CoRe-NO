"""Continue a superposition by its dispersion relation on the full gap.

Each channel evaluates a sinusoidal plane component with latent
space and temporal scales. Observe only exterior differences.
Project out an arbitrary static field. The transfer is a response
in the same component, at the requested times and sites. A separate
unconstrained spatial head can handle departures from this model.
"""
import math
import torch
from torch import nn
from inverse29.generators import grid
from design43 import continuum as U,paths as P,designs as D,aperture as A,junction as J
from . import witness as W


def frequencies(n):
    # Wavevectors in index coordinates. A continuum of speeds and
    # spatial scales, including weak temporal variation.
    v=torch.quasirandom.SobolEngine(3,scramble=True,seed=4417881).draw(n,dtype=torch.float64)
    k=.068*(42.**v[:,0])
    theta=2.*math.pi*v[:,1]
    w=.047*(65.**v[:,2])
    return torch.stack([k*theta.cos(),k*theta.sin(),-w],1)


def harmonics(t):
    return torch.cat([t.cos(),t.sin()],1)


def dictionary(n,mode):
    xyz=torch.tensor(grid("Thermal1Now")[:75],dtype=torch.float64)
    target=torch.cartesian_prod(torch.arange(4),torch.arange(4)).double()-1.5
    k=frequencies(n)
    gram=harmonics(xyz@k.T)
    # Remove each station mean for all observed and hypothesized
    # waves. Normalize by the energy of a unit-amplitude mode.
    same=(xyz[:,None,:2]==xyz[None,:,:2]).all(2).double()
    b=gram-(same/same.sum(1,keepdim=True))@gram
    real,imag=b.chunk(2,1)
    norm=(real.square()+imag.square()).sum(0).clamp_min(.00001).sqrt()
    w=k[:,2]
    shift=target@k[:,:2].T
    dy=harmonics(shift+2.*w)-harmonics(shift+w)
    # Explicit negative controls keep the same observation basis.
    if mode in ("Misalign","Tangle"):
        r=torch.Generator().manual_seed(4416371)
        if mode=="Misalign":
            # Change only the target locations independently for
            # each wave. Preserve its time dependence and energy.
            u=torch.rand(16,n,generator=r).argsort(0)
            dy=dy.gather(0,torch.cat([u,u],1))
        else:
            p=torch.randperm(n,generator=r)
            dy=dy.index_select(1,torch.cat([p,p+n]))
    if mode=="Away":dy=harmonics(shift-2.*w)-harmonics(shift-w)
    gain=norm.repeat(2)
    return (b/gain).float(),(dy.T/gain[:,None]).float()


class Harmonics(nn.Module):
    def __init__(self,n,width,mode):
        super().__init__()
        analysis,synthesis=dictionary(n,mode)
        self.register_buffer("coeff",analysis)
        self.register_buffer("forward_map",synthesis)
        self.mix=nn.Linear(width,2*n)
        self.energy=nn.Linear(n,width,bias=False)
        self.mode=mode
        self.read=nn.Linear(2*n,2*n,bias=False)
        if mode=="FreeMap":
            self.forward_map=nn.Parameter(self.forward_map)

    def analyze(self,wave):
        # Only the 75 available entries of the reflected 84-site grid.
        z=wave[...,:75]@self.coeff
        re,im=z.chunk(2,-1)
        energy=(.01+re.square()+im.square())
        power=self.energy(energy.log().clamp(-4.,4.))
        return z,torch.cat([energy,energy],-1).rsqrt(),power

    def forward(self,h,z,unit):
        v=self.mix(h)
        # Learn a signed complex admittance. In the strict version
        # each wave can retain its own phase or flip by pi only.
        if self.mode=="StrictRay":
            a,b=v.chunk(2,-1)
            v=torch.cat([a+.25*b,0.*b],-1)
        u=z*(.3+.7*unit)
        linear=self.read(u)
        if self.mode in ("NoMix","StrictRay"):linear=linear*0.
        q=P.multiply(u+.45*linear,v)
        return q@self.forward_map


class Field(U.Field):
    def __init__(self,bank,width,rank,mode):
        super().__init__(bank,width,rank,"NoLong")
        self.travel=Harmonics(224,width,mode)
        self.variant=mode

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
        zeta,zinv,power=self.travel.analyze(wave)
        path,ex=U.kernel(wave@self.transforms,self.mode,self.advance)
        spectrum=(wave@self.patch).reshape(len(wave),4,4,12)@self.planes
        phase=P.H.C.contrasts(spectrum,self.pairs)
        motion=P.H.jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        which=actions[:,None].expand(-1,4,-1).to(f)
        signed,drift=U.flow((f[...,:84]@self.derivative)*(scale/norm)[:,None],
                          v[...,:8],which,self.mode)
        delta=self.phase(torch.cat([phase,.49*motion,.70*side,which],-1))
        h=self.trunk(self.scale(ev)+1.56*r.tanh()*l.tanh()+.80*delta+
                     .68*self.witness(path)+.46*self.drift(drift)+.34*power)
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
        rays=self.travel(h,zeta,zinv)
        if self.variant=="Empty":rays=rays*0.
        flux=flux+.82*guided+.47*rays
        flux=flux.gather(2,self.restore[None].expand(len(h),-1,-1))*sign
        parts=(act+.34*flux)*rate[:,None]
        return parts.mean(1),parts,h.mean(1)


class Reader(W.Reader):
    def __init__(self,bank,key="Carry",width=288,rank=320,fixed=None):
        nn.Module.__init__(self)
        self.sensor=D.Sensor()
        self.kind=key
        self.fixed=fixed
        self.paired=16
        self.learn=.84
        self.channel=Field(bank,width,rank,key)
        self.policy=J.Signals(self.sensor.enc)
        self.risk=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,2))
        self.balanced=True
        self.witness=W.Witness()
