"""Compare an exterior-consistent readout to capacity and phase controls."""
import numpy as np
import torch
from torch import nn
from reach33 import innovation as I
from continuum25 import channels as C
from . import geometry as G

TYPES=("Joint","Direct","Independent","Static","Standing","Scramble","NoPart",
       "NoAngle","Unlinked","Tied","Native","NoPolarity","Fast",
       "NoPrior")


def rms(x,floor=1.e-16):
    return x.square().mean(-1,keepdim=True).clamp_min(floor).sqrt()


def product(a,b):
    return (a.transpose(0,1)@b).transpose(0,1)


class Lift(I.Encode):
    def __init__(self,data,native=False,odd=True):
        self.native,self.odd=native,odd
        super().__init__(data,True)

    def features(self,x):
        if self.native:return super().features(x)
        v,d,r,s=I.V.normalize(x,self.ends,self.lv.to(x),self.lift.to(x))
        a=x-x[:,:1]
        den=s.clamp_min(1.e-20)
        t=(s*r).clamp_min(1.e-20)
        recent=rms((x[:,:8]-x[:,8:16])/t)
        # Reflection may reverse the stratification direction. Keep
        # its sign available without any temperature zero or label.
        grad=(a[:,:2]-a[:,2:4]).mean(1,keepdim=True)/den
        low=(a[:,4:6]-a[:,6:8]).mean(1,keepdim=True)/den
        polarity=grad.abs()-low.abs()
        gate=polarity.mul(2.9).sigmoid()*((.48-r)*12.).sigmoid()
        if not self.odd:gate=gate*0.
        sign=1.-2.*gate[:,None]*self.flip
        z=torch.cat([v,d],2)*sign
        stats=torch.cat([r,r.clamp_min(1.e-12).log().clamp(-14.,3.),r.sqrt(),
                         gate,polarity,grad.abs(),recent,low.abs()],1)
        return z,stats.clamp(-16.,16.),sign,t


class Reader(nn.Module):
    def __init__(self,style="Joint",data=None,width=384):
        super().__init__()
        assert style in TYPES
        self.style=style
        self.enc=Lift(data,native=style=="Native",odd=style!="NoPolarity")
        for key,v in G.build(style).items():self.register_buffer(key,v)
        n=2 if style=="Fast"else 3
        self.body=nn.Sequential(nn.Linear(432,width),*(C.Unit(width)for _ in range(n)),
                                 nn.LayerNorm(width))
        self.out=nn.Sequential(nn.Linear(width,width*2),nn.SiLU(),
                  nn.Linear(width*2,160 if style in ("Direct","Independent")else 512))
        if self.style=="Tied":del self.out
        self.conf=nn.Sequential(nn.Linear(width+32,112),nn.SiLU(),nn.Linear(112,6))
        if style in ("Direct","Independent","NoPart","Unlinked","NoPrior"):
            self.gates=None
        else:self.gates=nn.Linear(width,512)
        self.register_buffer("core",self.enc.core.clone())

    def forward(self,x):
        v,_,sign,t=self.enc(x)
        # The 55 raw differences are in the original physical frame.
        # Each orientation uses its own physical-to-latent map.
        d=(x.index_select(1,self.ends[0])-x.index_select(1,self.ends[1]))/t
        u=d[:,None].expand(-1,4,-1)
        init=product(u,self.matrix)
        coef=product(u*sign,self.inverse)
        h=self.body(v)
        z=None if self.style=="Tied"else self.out(h)
        if self.style in ("Direct","Independent"):
            field=z*sign
        else:
            if self.style=="Tied":z=.9*self.gates(h).tanh()*coef
            elif self.style not in ("NoPrior","NoPart","Unlinked"):
                z=z+.45*self.gates(h).tanh()*coef
            field=init+product(z,self.free)*sign
        gain=(40.*t)[:,None]
        def orient(q):
            return q.gather(2,self.undo[None].expand(len(x),-1,-1))*gain
        full=orient(field)
        base=orient(init).mean(1)
        out=full.mean(1)
        hook=full.detach().index_select(2,self.core)
        m=hook.mean(1)
        det=40.*t
        f=torch.cat((h.detach().mean(1),m/det,
              ((hook-m[:,None]).square().mean(1)).sqrt()/det),1)
        q=self.conf(f.detach().clamp(-14.,14.))
        return out,(base,full,det,q)


def path_matrix():
    # A unitary k=1 Fourier coefficient and a same-flank oriented
    # quadrature at each distance. Compare the radial phase with
    # respect to depth one in the same quadrant of each example.
    j=np.arange(160).reshape(4,4,10)
    return np.stack((j[:,:,:5],j[:,:,::-1][:,:,:5]),1).copy()


def phase(x):
    v=x.reshape(-1,4,4,10)
    a=v[:,0]-v[:,2]
    b=v[:,3]-v[:,1]
    # virtual row orientation first in from either end
    def pair(t):return torch.cat([t[:,:,:5],t[:,:,5:].flip(2)],1)
    u=pair(a)
    w=pair(b)
    first=u[:,:,:1]
    last=w[:,:,:1]
    real=u[:,:,1:]*first+w[:,:,1:]*last
    imag=w[:,:,1:]*first-u[:,:,1:]*last
    return torch.stack([real,imag],-1).flatten(1)


def loss(p,y,q,net):
    base,view,scale,conf=q
    take=lambda x:x.index_select(-1,net.core)
    err=rms(take(p-y),.00002)
    ref=rms(take(y),.00002)
    alt=rms(take(base-y),.00002)
    ent=rms(y,.00005)
    weight=.55*(.01+ent).rsqrt().clamp(.25,5.)+.45/scale.clamp_min(.04)
    obj=err+.32*rms(p-y,.00004)+.06*rms(view-y[:,None],.00009).mean(1)
    # Learn the displacement of the phase fronts, including amplitude.
    # A low-amplitude answer experiences a bounded gradient at zero.
    if net.style not in ("NoAngle","Independent","Fast"):
        z=phase(p)
        t=phase(y)
        gain=(z*t).mean(1,keepdim=True)
        f=(.028*ent.square()).square()
        cos=gain/(rms(z,.000000000001).square()+f).sqrt()/rms(t,1.e-11)
        obj=obj+.071*ent*(1.-cos)
    y0=take(y)
    p0=take(p.detach())
    corr=(y0*p0).mean(1,keepdim=True)/(ref*rms(p0,1.e-10))
    yes=torch.cat([err<ref,err<alt,err<.75*ref,err<.5*ref,
                   corr>0.,corr>.5],1).float()
    penalty=nn.functional.binary_cross_entropy_with_logits(conf,yes)
    return (weight*obj).mean()+.025*penalty
