"""Conditional spatial directions learned from binned traveling characteristics.

Estimate contributions with separate speeds but shared exterior projections.
Train the direction at several spatial/temporal scales with an auxiliary
copy of the lag-difference field. The learned gate estimates how much
predictive error is paid by each component. Known exterior measurements
and geometric distances are the only arguments.
"""
import math
import torch
from torch import nn
from . import cone


TYPES=("Window","WindowNoGain","WindowFree","WindowTiny","WindowWide",
       "WindowDirect","WindowNoPhase",
       "WindowAffine","WindowUnit","WindowFreeze","WindowMoment",
       "WindowGate","WindowNative","WindowLag","WindowFast","WindowSingle")
PILOT=("Window","WindowFree","WindowDirect","WindowNoPhase","WindowTiny",
       "WindowGate","WindowMoment","WindowAffine","WindowLag","WindowNoGain")


def unit(x):
    return x/cone.rms(x)


def decompose(q):
    # Body x resolution x 4 x 10. Orthogonal projections of two
    # spatial coordinates, then split temporal mean and fluctuation.
    a=q.unflatten(-1,(4,4,10))
    m=a.mean((-2,-1),True)
    across=a.mean(-2,True)
    lateral=a.mean(-1,True)
    p=torch.stack((m.expand_as(a),(across-m).expand_as(a),
                   (lateral-m).expand_as(a),a-across-lateral+m),-4)
    c=p.mean(-3,True)
    return torch.cat([c.expand_as(p),p-c],-4).flatten(-3)


def filt(q):
    a=q.unflatten(-1,(4,4,10))
    b=a.mean(-3,True)
    f=a-b
    t=f[...,0,:,:]-f[...,2,:,:]
    z=f[...,1,:,:]-f[...,3,:,:]
    return torch.cat([t.flatten(-2),z.flatten(-2)],-1)


class Reader(cone.Reader):
    def __init__(self,k,data=None,width=None,rank=None):
        assert k in TYPES
        w=width or (512 if k=="WindowWide"else 288 if k in ("WindowTiny","WindowFast")else 384)
        n=rank or (288 if k=="WindowWide"else 128 if k=="WindowTiny"else 192)
        super().__init__("Cone",data,w,n)
        self.kind=k
        self.head=nn.Linear(w,16)
        self.unroll=nn.Linear(w,32)
        self.polar=nn.Linear(w,32)
        self.readout=nn.Linear(336,32,bias=False)
        self.native=k=="WindowNative"
        if self.native:self.raw=nn.Linear(432,w)
        if k=="WindowFreeze":self.phi.requires_grad_(False)
        self.register_buffer("kernel",torch.tensor([1.,.30,.15,.12,.30,.56,.35,.28]))

    def forward(self,x):
        k=self.kind
        f,_,sign,t=self.enc(x)
        h=self.context(f)
        features=f[...,:336]
        a,b,c,d=self.factors(h).chunk(4,-1)
        v=self.code(features)
        u,w=v.chunk(2,-1)
        cr,ci=u.chunk(2,-1)
        scale=.28+.82*a
        rot=.82*b
        wave=torch.cat((scale*cr-rot*ci,scale*ci+rot*cr),2)
        phi=cone.cross_basis(self.loc,self.phi,"Cone",self.intervene)
        if k=="WindowFree":phi=phi*0.+self.learned
        else:phi=phi+0.*self.learned
        physical=wave@phi.T
        free=(w*torch.cat((c,d),2))@self.free.T
        if k=="WindowDirect" or self.intervene=="NoCone":physical=physical*0.
        if k=="WindowSingle" or self.intervene=="NoSkip":free=free*0.
        def align(q):
            return q.gather(2,self.enc.undo[None].expand(len(q),-1,-1))*sign
        views=align(physical+free)
        basis=decompose(views.mean(1))
        observed=h.mean(1)
        g1,g2=self.head(observed).chunk(2,-1)
        gain=.95+.72*torch.tanh(g1)
        if k=="WindowGate":gain=2.*g1.sigmoid()
        if k=="WindowNoGain"or self.intervene=="NoGain":gain=gain*0.+1.
        target=(gain[:,:,None]*basis).sum(1)
        # A second direction regresses the signed first moment of a
        # unit-length response. It cannot condition on its true size.
        r=self.readout(features)*self.polar(h)
        aux,aux2=r.chunk(2,-1)
        sign2=torch.searchsorted(self.core,self.enc.undo.index_select(1,self.core))
        def fix(t):return t.gather(2,sign2[None].expand(len(t),-1,-1)).mean(1)
        direct=fix(aux)
        alt=fix(aux2)
        mag=self.unroll(observed)
        unit=40.*t
        return target*unit,(unit,views.mean(1),basis,gain,g2,direct,alt,mag,
                            align(physical).mean(1))


def loss(p,y,q,net):
    t,local,basis,gain,g2,direct,alt,mag,wave=q
    k=net.kind
    f=lambda z:z.index_select(-1,net.core)
    norm=cone.rms
    cost=(.022+t)
    if k=="WindowAffine":cost=.23+t
    if k=="WindowUnit":cost=t.clamp_min(.0004)
    order=decompose(y)
    base=norm(f((p-y)/cost))+.26*norm((p-y)/cost)
    aux=norm(f((local*t-y)/cost))
    mult=norm((basis*t[:,None]-order)/cost[:,None])
    weight=(net.kernel[None,:,None]*mult).sum(1)
    phase=norm(filt((p-y)/cost))
    hidden=(t*wave-y)/cost
    physical=norm(f(hidden))
    q=f(y)
    a=f(p)
    truth=q/norm(q)
    direction=(direct-truth).square().mean(1,True)
    torque=((alt-f(y-p.detach())/norm(f(y-p.detach())))**2).mean(1,True)
    u=norm(q)
    delta=norm(a-q)
    score=((u-delta)/norm(a)).detach().clamp(-1.,1.)
    hit=(u>delta).float()
    prob=nn.functional.binary_cross_entropy_with_logits(mag[:,:1],hit,reduction="none")
    scale=norm(f(basis)*t[:,None]-f(order))
    value=(norm(f(order))-scale)/norm(f(basis)*t[:,None])
    response=(g2-value.squeeze(2).detach().clamp(-1.,1.)).square().mean(1,True)
    stat=(mag[:,1:2]-score).square()+prob+response
    use=.026 if k=="WindowMoment"else .008
    z=base+.105*aux+.105*weight+.052*physical
    if k!="WindowDirect":z=z+(.058 if k=="WindowLag"else .015)*phase
    if k in ("WindowNoGain","WindowFast"):use=0.
    return (z+use*(direction+torque+stat)).mean()


def create(name,data):
    return Reader(name,data),loss
