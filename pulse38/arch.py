"""Two-face inference for propagating and evanescent latent fields.

The unknowns are *incoming amplitudes*. Exterior data enter twice,
as a drive and as evidence against each joint propagation law. Left
and right incidence are inferred simultaneously in even and odd
coordinates. Only two scalar normal equations per mode are required.
"""
import math
import numpy as np
import torch
from torch import nn
from relay35 import chain,gauge,jets
from continuum25 import channels as C
from inverse29.generators import grid


TYPES=("Ports","PortsOnly","PortsLoose","PortsNoPhase","PortsNoClock",
       "PortsNoLink","PortsEven","PortsOdd","PortsSlope","PortsWide",
       "PortsStatic","PortsLinear","PortsNear","PortsNorm","PortsSoft",
       "PortsDirect","PortsSmall","PortsNoJet","PortsNoLag",
       "PortsLocal","PortsNative","PortsSep","PortsEmpty",
       "PortsFlat","PortsOrbit","PortsStable","PortsSine","PortsHalf")
PILOT=("Ports","PortsOnly","PortsDirect","PortsLoose","PortsNorm",
       "PortsOdd","PortsNoPhase","PortsNoLink","PortsNear","PortsWide",
       "PortsNoClock","PortsNative")


def axes():
    # Domain between the two outermost rows, including both at 0,13.
    xyz=grid(chain.MODE)
    j={tuple(l):i for i,l in enumerate(xyz[:75])}
    e=np.eye(84)
    a=np.array([[e[j[v,w,t]]-e[j[v,w,t-1]]
                 for t in (-2,-1,0)for v in (-1.5,-.5,.5,1.5)]
                for w in (-6.5,-5.5,6.5,5.5)])
    assert a.shape==(4,12,84) and (a.sum(-1)==0).all()
    return torch.as_tensor(a.reshape(-1,84).T.copy(),dtype=torch.float32)


def basis(k,decay,idx):
    # k,decay are (...,m). idx is (n,1).
    phi=k.unsqueeze(-2)*idx
    envelope=(-decay.unsqueeze(-2)*idx).exp()
    return envelope*phi.cos(),envelope*phi.sin()


def identify(q,r,d,e,prior,lam,near=False):
    """Estimate one parity eigenchannel, including a small-source prior.

    d,e = real/imag readout on the two measured depths
    q,r = real/imag readings on the same rows
    prior has shape (...,2,m). Sum over the two depths.
    """
    wr=d.square()+e.square()
    if near:
        q,r,d,e,wr=(v[...,1:2,:] for v in (q,r,d,e,wr))
    gram=wr.sum(-2)
    norm=gram+lam
    u,v=prior.unbind(-2)
    x=((d*q+e*r).sum(-2)+lam*u)/norm
    y=((d*r-e*q).sum(-2)+lam*v)/norm
    return x,y,gram


def propagate(obs,phase,decay,prior,lam,idx,style="Ports"):
    # q,r shape (...,2 shores,2 depths,m)
    q,r=obs.chunk(2,-1)
    a,b=basis(phase,decay,idx)
    ar,br=a.flip(-2),b.flip(-2)
    if style=="PortsNoLink":
        ar,br=ar*0.,br*0.
    # Diagonalize the two-by-two reversal using sum and difference.
    s,t=q.unbind(-3)
    u,v=r.unbind(-3)
    wr=torch.stack((a+ar,a-ar),-3)
    wi=torch.stack((b+br,b-br),-3)
    f=torch.stack((s+t,s-t),-3)
    g=torch.stack((u+v,u-v),-3)
    h,j,strength=identify(f,g,wr[...,:2,:],wi[...,:2,:],prior,lam,style=="PortsNear")
    x,y=h.unsqueeze(-2),j.unsqueeze(-2)
    if style=="PortsEven":x,y=x[...,:1,:,:],y[...,:1,:,:];wr,wi=wr[...,:1,:,:],wi[...,:1,:,:]
    field_r=(wr*x-wi*y).sum(-3)*.5
    field_i=(wr*y+wi*x).sum(-3)*.5
    return field_r[...,2:12,:],field_i[...,2:12,:],strength


def phase_table(n):
    rng=torch.quasirandom.SobolEngine(3,scramble=True,seed=3808511)
    a,b,c=rng.draw(n).T
    return torch.stack(((a-.5)*3.3,(.032+2.63*b.square()),.04+.08*c),-1)


def rms(y):
    return y.square().mean(-1,keepdim=True).clamp_min(1.e-12).sqrt()


class Reader(chain.Reader):
    def __init__(self,k,data=None,width=None,size=None):
        assert k in TYPES
        w=width or (512 if k=="PortsWide"else 288 if k=="PortsSmall"else 384)
        m=size or (80 if k=="PortsWide"else 32 if k=="PortsSmall"else 48)
        super().__init__("Cues",None,w)
        self.kind=k
        self.n=m
        self.enc=gauge.Invariants("Clock",data) if k!="PortsNative" else chain.Lift(data,native=True)
        self.register_buffer("jet",jets.derivative())
        self.register_buffer("pool",jets.pooling())
        self.register_buffer("diff",axes())
        self.register_buffer("z",torch.arange(14).float()[:,None])
        self.register_buffer("time",torch.arange(-1,3).float()[:,None])
        self.register_buffer("initial",phase_table(m))
        self.register_buffer("mirror",torch.tensor([2,3,0,1]))
        self.dynamic=nn.Linear(121,w,bias=False)
        self.pairwise=nn.Linear(432,w*2,bias=False)
        if k not in ("PortsOdd","PortsOrbit","PortsSine"):del self.pairwise
        else:del self.read
        self.body=nn.Sequential(*list(self.body.children())[:-1],C.Unit(w),nn.LayerNorm(w))
        self.layer=nn.Linear(12,m*2,bias=False)
        self.solve=nn.Linear(w,m*10)
        self.decode_ports=nn.Linear(2*m,4,bias=False)
        self.frac=nn.Linear(w,16)
        self.use_skip=k not in ("PortsOnly","PortsOdd","PortsSine","PortsEmpty","PortsLinear")
        if not self.use_skip:del self.out
        self.odd=k in ("PortsOrbit","PortsSine","PortsOdd")
        if k=="PortsOrbit":self.oddmap=nn.Linear(168,w,bias=False)
        self.intervene=None

    def features(self,x):
        k=self.kind
        f,_,sign,t=self.enc(x)
        a,b=(f[...,84:168]@self.basis).chunk(2,-1)
        a,b=a.index_select(-1,self.pair),b.index_select(-1,self.pair)
        r,s=chain.cross(a,b)
        local=jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        lag=torch.cat((r,s,.27*(a.abs() if self.odd else a)),-1).clamp(-3.,3.)
        if k=="PortsNoLag":lag=lag*0.
        if k=="PortsNoJet":local=local*0.
        if self.odd:
            # Exact sign-even conditioning. Separate the even features
            # from the signed first 336 entries before the product.
            a,b=self.pairwise(torch.cat((f[...,:336],0.*f[...,336:]),-1)).chunk(2,-1)
            base=2.*torch.tanh(a)*torch.tanh(b)
        else:base=self.read(f)
        h=self.body(base+.55*self.extra(lag)+.38*self.dynamic(local))
        return h,f,sign,t

    def continuation(self,h,f):
        k=self.kind
        a,b=h.shape[:2]
        src=(f[...,84:168]@self.diff).reshape(a,b,2,2,12)
        v=self.layer(src)
        # Learned incidence prior in even and odd coordinates. The
        # exponent may change with the exterior but is common to
        # both directions and all distances in a single calculation.
        out=self.solve(h)
        g=out.index_select(1,self.mirror)
        phase,decay,lag,amp,mix,noise,pr,pi,dr,di=out.chunk(10,-1)
        lk,ld,lt,la,_,ln,sr,si,tr,ti=g.chunk(10,-1)
        omega,clock,rate=self.initial.T
        phase=omega+.66*torch.tanh(.45*(phase+lk))
        lag=clock+.75*torch.tanh(.45*(lag+lt))
        decay=rate*(.13+1.67*torch.sigmoid(.5*(decay+ld)))
        ridge=.002+.25*torch.sigmoid(.5*(noise+ln)-1.)
        if k=="PortsNoPhase" or self.intervene=="NoPhase":phase=phase*0.
        if k=="PortsNoClock" or self.intervene=="NoClock":lag=lag*0.
        if k=="PortsStatic":phase=phase*0.+omega;decay=decay*0.+rate;lag=lag*0.+clock
        if self.intervene=="Reverse":lag=-lag
        if self.intervene=="ReverseDepth":phase=-phase
        if k=="PortsStable":ridge=.08+ridge
        if k=="PortsSlope":ridge=.0005+.012*ridge
        if k=="PortsFlat":decay=decay*0.
        prior=torch.stack([pr+sr,pi+si,dr-tr,di-ti],-2).reshape(a,b,2,2,-1)
        if self.odd:
            prior=prior*v.mean((-3,-2,-1),keepdim=True)
        if k in ("PortsEmpty","PortsLinear","PortsOnly","PortsSine"):prior=0.*prior
        if k=="PortsLoose":v=0.*v
        if k=="PortsLinear":ridge=ridge*0.+.06
        if k=="PortsSep" or self.intervene=="Shuffle":
            v=torch.stack((v[:,:,0],v[:,:,1].roll(3,-1)),2)
        if k=="PortsLinear":
            phase=phase*0.+omega;decay=decay*0.+rate;lag=lag*0.+clock
        c,d,beta=propagate(v,phase,decay,prior,ridge.unsqueeze(-2),self.z,
                           "PortsNoLink"if self.intervene=="NoLink"else k)
        gain=(1.+.38*(amp+la).tanh())*.86
        if k=="PortsLinear":gain=gain*0.+1.
        if k=="PortsSoft":
            gain=gain*beta.amin(-2)/(beta.amin(-2)+.15)
        t=self.time
        if self.intervene=="Delay":t=t-.5
        if self.intervene=="Advance":t=t+.5
        cos,sin=basis(lag,lag*0.,t)
        # Two small real matrix products per mode. Keep the spatial
        # and temporal rotations factorized. Mix only after composing.
        cos=cos*gain.unsqueeze(-2)
        sin=sin*gain.unsqueeze(-2)
        real=c.unsqueeze(-3)*cos.unsqueeze(-2)+d.unsqueeze(-3)*sin.unsqueeze(-2)
        imag=d.unsqueeze(-3)*cos.unsqueeze(-2)-c.unsqueeze(-3)*sin.unsqueeze(-2)
        field=self.decode_ports(torch.cat((real,imag),-1))
        p=field.transpose(-1,-2).flatten(2)
        return p,beta,mix

    def forward(self,x):
        k=self.kind
        h,f,sign,t=self.features(x)
        wave,beta,mix=self.continuation(h,f)
        if self.use_skip:
            if k=="PortsOrbit":
                skip=self.out[2].weight
                v=self.oddmap(f[...,:168])
                direct=nn.functional.linear(torch.cat((v*h,v),-1),skip)
                direct=direct+0.*self.out(h)
            else:direct=self.out(h)
        else:direct=wave*0.
        if k=="PortsDirect" or self.intervene=="Direct":wave=wave*0.
        if k=="PortsLocal":direct=direct*.28
        if k=="PortsHalf":wave=wave*.28
        if k=="PortsOdd":wave=wave*(1.+.25*mix.mean(-1,True).tanh())
        # Reliability is learned across temporal and transverse channels.
        factor=2.*self.frac(h).sigmoid().repeat_interleave(10,dim=2)
        if k in ("PortsLinear","PortsNorm"):factor=factor*0.+1.
        primary=direct+wave*factor
        def aligned(v):
            return v.gather(2,self.enc.undo[None].expand(len(x),-1,-1))*sign
        scale=40.*t
        return aligned(primary).mean(1)*scale,(scale,aligned(primary)*scale[:,None],
                aligned(wave*factor).mean(1)*scale,beta)


def loss(p,y,q,net):
    scale,views,wave,info=q
    f=lambda z:z.index_select(-1,net.core)
    k=net.kind
    # Dimensionless loss at all physical amplitudes. Unit action at
    # a fixed exterior tends to zero on unobserved stationary fields.
    unit=(.032+scale) if k!="PortsNorm" else scale.clamp_min(1.e-6)
    normalize=lambda v:v/unit
    target=normalize(y)
    delta=normalize(p-y)
    overall=rms(f(delta))+.22*rms(delta)+.065*rms(f(views-y[:,None])/unit[:,None]).mean(1)
    penalty=rms(f(normalize(wave-y)))
    if k=="PortsDirect":penalty=penalty*0.
    return (overall+.125*penalty).mean()


def create(k,bank):
    return Reader(k,bank),loss
