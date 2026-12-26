"""Conditional transfer between observable difference orders.

There is a 4 x 2 x 2 x 4 rectangle of reports plus shorter site
traces. Distinguish orders on each exterior axis before lifting, so
a small change of curvature is represented separately from a large
but nearly stationary profile. The reader infers signed amplitudes,
an invariant agreement field and variation at successive future times.
"""
import math
import torch
from torch import nn
from continuum25 import channels as C
from relay35 import gauge
from inverse29.generators import grid


TYPES=("Axis","AxisWide","AxisMulti","AxisDense","AxisTied","AxisPlain",
       "AxisShared","AxisCoarse","AxisSoft","AxisMean","AxisRaw","AxisFlat",
       "AxisNoPhase","AxisNoClock","AxisNoSmall","AxisLinear","AxisSlow",
       "AxisFast","AxisLight","AxisHigh","AxisLoc","AxisAuto","AxisOrder",
       "AxisJoint","AxisOdd","AxisBoth")


def levels(n):
    # Orthogonal polynomial contrasts on centered samples.
    t=torch.arange(n,dtype=torch.double)-(n-1)/2.
    b=torch.stack([t**i for i in range(n)],1)
    q,r=torch.linalg.qr(b)
    return (q*r.diag().sign()).float().contiguous()


def maps():
    xyz=grid("Thermal1Now")
    ix={tuple(v):j for j,v in enumerate(xyz[:75])}
    select=[ix[x,s*y,t] for t in (-3,-2,-1,0)for s in (-1.,1.)
            for y in (5.5,6.5)for x in (-1.5,-.5,.5,1.5)]
    a=torch.eye(84)[:,select]
    b=torch.kron(torch.kron(levels(4),torch.eye(2)),torch.kron(levels(2),levels(4)))
    # Slots (time order, tangential order, depth order, side).
    v=(a@b).unflatten(1,(4,2,2,4)).permute(0,1,4,3,2).reshape(84,64)
    take=torch.eye(84)[:,[ix[x,y,t] for t in (-1,0)for x in (-5.5,5.5)
                          for y in (-.5,.5)]]
    return v.contiguous(),(take[:,:4]-take[:,4:]).contiguous()


def basis():
    # Time / tangential / transverse contrasts on the full strip.
    return torch.kron(torch.kron(levels(4),levels(4)),levels(10))


def mag(z):
    return z.square().mean(-1,True).clamp_min(1.e-14).sqrt()


def lift(f,m,edge,variant):
    u=f[...,:84]
    a=u@m[:,:16]
    b=f[...,84:168]@m[:,16:]
    c=f[...,84:168]@edge
    r=torch.cat([a,b],-1).unflatten(-1,(16,4))
    e=mag(r)
    g=(r/(e+.0017)).flatten(-2)
    tail=(e+.00015).log().squeeze(-1)
    if variant=="AxisNoSmall":
        g=(r/(e+.17)).flatten(-2)
        tail=(e+.17).log().squeeze(-1)
    if variant=="AxisNoClock":
        g=torch.cat([g[...,:16],g[...,16:]*0.],-1)
        tail=tail*0.
    # A path can be supported by agreement or disagreement across
    # both scale and time orders. Flag the sign, not just energy.
    h=g.reshape(*f.shape[:2],4,4,4)
    n=h*h.roll(1,2)
    p=h*h.roll(1,3)
    if variant=="AxisNoPhase":
        p=p.abs()
        n=n.abs()
    if variant=="AxisPlain":
        p=p*0.
        n=n*0.
        g=g*0.
        tail=tail*0.
    stats=torch.cat([n.flatten(2),p.flatten(2),tail*.41,
                    c.abs(),mag(c).log().clamp(-8.,6.),f[...,336:]],-1)
    return torch.cat([f[...,:336],g,c],-1),stats


class Axis(nn.Module):
    def __init__(self,k,bank=None,width=None):
        super().__init__()
        assert k in TYPES
        self.kind=k
        self.intervene=None
        self.enc=gauge.Invariants("Clock",bank)
        self.register_buffer("core",self.enc.core.clone())
        m,e=maps()
        self.register_buffer("stencil",m)
        self.register_buffer("endpoints",e)
        self.register_buffer("basis",basis())
        width=width or (384 if k in ("AxisWide","AxisDense") else 192 if k=="AxisLight" else 256)
        rank=384 if k in ("AxisWide","AxisMulti","AxisDense") else 256
        if k=="AxisLight":rank=192
        self.pair=nn.Linear(404,2*width,bias=False)
        self.condition=nn.Linear(245,width)
        blocks=2 if k in ("AxisFast","AxisLight") else 5 if k=="AxisDense" else 3
        self.trunk=nn.Sequential(*(C.Unit(width)for _ in range(blocks)),nn.LayerNorm(width))
        self.field=nn.Linear(404,2*rank,bias=False)
        self.kernel=nn.Sequential(nn.Linear(width,2*width),nn.SiLU(),nn.Linear(2*width,2*rank))
        # Coefficients at different derivative orders receive different
        # amounts of regularization through an envelope. Keep a control
        # with an entirely free synthesis matrix.
        self.relay=nn.Linear(rank,160,bias=False)
        self.free=nn.Linear(rank,160,bias=False)
        powers=torch.cartesian_prod(torch.arange(4),torch.arange(4),torch.arange(10))
        self.register_buffer("powers",powers)
        w=(1.+.44*powers[:,0].float().square()+.16*powers[:,1].float().square()+
            .065*powers[:,2].float().square()).rsqrt()
        self.register_buffer("envelope",w)
        if k in ("AxisBoth","AxisLoc","AxisOdd"):
            self.extra=nn.Linear(404,width)
            self.other=nn.Linear(width,160)
        if k in ("AxisMulti","AxisJoint","AxisAuto"):
            self.blend=nn.Linear(width,rank)
            self.closure=nn.Linear(rank,rank,bias=False)

    def forward(self,x):
        f,_,sign,t=self.enc(x)
        key=self.kind
        variant=self.intervene or key
        features,obs=lift(f,self.stencil,self.endpoints,variant)
        u,v=self.pair(features).chunk(2,-1)
        if key=="AxisRaw":signal=u*v
        elif key=="AxisMean":signal=(u*v).tanh()
        else:signal=u.tanh()*v.tanh()
        hidden=1.66*signal+self.condition(obs)
        if key in ("AxisBoth","AxisLoc","AxisOdd"):
            hidden=hidden+self.extra(features)
        h=self.trunk(hidden)
        c,q=self.field(features).chunk(2,-1)
        a,b=self.kernel(h).chunk(2,-1)
        if key=="AxisLinear" or variant=="Blind":a,b=a*0.,b*0.
        z=c*(a+.28)
        if key in ("AxisMulti","AxisJoint","AxisAuto"):
            z=z+.45*self.closure(z)*self.blend(h)
        d=self.relay(z)
        if key!="AxisFlat":d=d*self.envelope
        if variant=="Reverse":d=d*(1.-2.*(self.powers[:,0]%2))
        if variant=="Mirror":d=d*(1.-2.*(self.powers[:,2]%2))
        if variant=="Smooth":d=d*(self.powers[:,2]<2)
        if variant=="Stationary":d=d*(self.powers[:,0]==0)
        out=d@self.basis.T
        skip=self.free((b+.14)*q)
        if key=="AxisTied" or variant=="NoSkip":skip=skip*0.
        if key=="AxisCoarse" or variant=="NoRelay":out=out*0.
        pred=out+skip*.64
        if key in ("AxisBoth","AxisLoc","AxisOdd"):
            aux=self.other(h)
            if key=="AxisLoc":pred=aux+pred*0.
            else:pred=pred+aux*(.61 if key=="AxisBoth" else .19)
        def align(z):
            return z.gather(2,self.enc.undo[None].expand(len(x),-1,-1))*sign
        unit=t*40.
        pieces=align(pred)
        return pieces.mean(1)*unit,(unit,pieces,align(out).mean(1))


def loss(p,y,q,net):
    unit,parts,order=q
    key=net.kind
    floor=.002 if key not in ("AxisSoft","AxisHigh","AxisJoint") else .024
    if key=="AxisSlow":floor=.0004
    den=unit+floor
    if key=="AxisShared":den=den.sqrt()
    core=lambda v:v.index_select(-1,net.core)
    diff=(p-y)/den
    obj=mag(core(diff))+.24*mag(diff)
    obj=obj+.084*mag(core((parts*unit[:,None]-y[:,None])/den[:,None])).mean(1)
    if key not in ("AxisLoc","AxisCoarse","AxisSoft","AxisJoint"):
        obj=obj+.054*mag(core((order*unit-y)/den))
    if key in ("AxisOrder","AxisAuto","AxisHigh"):
        d=diff@net.basis
        obj=obj+.06*mag(d/net.envelope)
    return obj.mean()


def create(name,bank):
    return Axis(name,bank),loss
