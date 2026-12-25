"""Exterior-only clocks and strain. No channel, native unit or zero is needed.

An offset and a positive change of unit act on observed levels. The
output consists entirely of increments. These readers respect that
action up to the stated floating-point floors. The old fixed-zero
readers are retained unchanged as paired controls.
"""
import numpy as np
import torch
from torch import nn
from reach33 import innovation as I
from relay34.continuation import Lift
from . import chain,losses

TYPES=("Clock","ClockPlain","ClockBig","ClockCuesBig","ClockOdd","ClockHard",
       "ClockMix","ClockSimple","ClockNorm","ClockRate","ClockWave","ClockMean",
       "ClockFused","ClockBare","ClockStep","ClockTrim","ClockScale","ClockL2")
PILOT=("Clock","ClockPlain","ClockBig","ClockCuesBig","ClockOdd","ClockHard",
       "ClockMix","ClockSimple","ClockNorm","ClockRate","ClockWave","ClockMean",
       "ClockFused","ClockBare","ClockStep","ClockTrim","ClockScale","ClockL2")


def rms(x):
    return x.square().mean(-1,keepdim=True).clamp_min(1.e-38).sqrt()


def lag():
    from .guard import addresses
    a=addresses()
    idx={tuple(row):i for i,row in enumerate(a.tolist())}
    pairs=[]
    for i,(r,c,t)in enumerate(a):
        if (r,c,t-2) in idx and (r,c,t-1) in idx:
            pairs.append([i,idx[r,c,t-1],idx[r,c,t-2]])
    assert len(pairs)==35
    return torch.as_tensor(np.asarray(pairs).T.copy(),dtype=torch.long)


class Invariants(Lift):
    def __init__(self,k,data):
        self.k=k
        nn.Module.__init__(self)
        self.register_buffer("times",lag())
        self.full=True
        for key,v in I.geometry().items():
            dtype=torch.long if v.dtype.kind in "iu" else torch.float32
            self.register_buffer(key,torch.as_tensor(v,dtype=dtype))
        for key,v in zip(("ends","lv","lift"),I.V.basis(I.D.C.A.MODE)):
            self.register_buffer(key,v)
        self.register_buffer("white",self.whiten(data))

    def features(self,x):
        v,d,r,s=I.V.normalize(x,self.ends,self.lv.to(x),self.lift.to(x))
        t=s*r
        den=s.clamp_min(1.e-17)
        u=t.clamp_min(1.e-17)
        a,b,c=x.index_select(1,self.times.flatten()).chunk(3,1)
        w=(a-b)/u
        h=(b-c)/u
        curve=rms(w-h)
        rate=rms(w)/(.1+rms(h))
        rec=rms((x[:,:8]-x[:,8:16])/u)
        m=(x[:,:2]-x[:,2:4]).mean(1,keepdim=True)
        n=(x[:,4:6]-x[:,6:8]).mean(1,keepdim=True)
        g=m.abs()/den
        j=n.abs()/den
        # A fast fluctuation and a reversible oscillation need not
        # carry the same information. Preserve the lag curvature.
        odds=3.3*(g-j-.2)+5.*(.33-r)
        prob=odds.sigmoid()
        if self.k in ("ClockHard","ClockWave"):prob=(odds>0.).to(x)
        elif self.k=="ClockOdd":prob=torch.ones_like(prob)
        elif self.k!="ClockMix":prob=torch.zeros_like(prob)
        sign=1.-2.*prob[:,None]*self.flip
        z=torch.cat((v,d),2)*sign
        log=r.clamp_min(1.e-13).log().clamp(-14.,3.)
        f=torch.cat((r,log,rec,curve,rate,g,j,odds.sigmoid()),1)
        if self.k in ("ClockSimple","ClockBare"):f=f*0.
        if self.k=="ClockMean":
            f=torch.cat((f[:,:6],x.mean(1,keepdim=True),den.log()),1)
        if self.k=="ClockNorm":
            # Soft magnitude-free training still uses an exterior-only
            # rate on every test window.
            f=torch.cat((r,log,rec,curve,rate,g,j,r.sqrt()),1)
        return z,f.clamp(-14.,14.),sign,t


class Reader(chain.Reader):
    def __init__(self,k,data=None,width=None):
        assert k in TYPES
        simple=k in ("ClockPlain","ClockBare","ClockBig")
        core="NoChain" if simple else ("Chain" if k in ("ClockStep","ClockWave") else "Cues")
        w=width or (512 if k in ("ClockBig","ClockCuesBig")else 384)
        super().__init__(core,None,w)
        self.enc=Invariants(k,data)
        self.kind=k
        if k=="ClockFused":
            self.extra=nn.Sequential(nn.Linear(128,w),nn.SiLU(),nn.Linear(w,w))

    def forward(self,x):
        p,(unit,)=super().forward(x)
        # Exact constant observations imply zero change in this
        # scale-equivariant model. No hidden fallback amplitude.
        return p,(unit,)


def loss(p,y,q,net):
    k=net.kind
    d=q[0].clamp_min(.006)
    if k in ("ClockNorm","ClockRate","ClockTrim","ClockScale","ClockL2"):
        if k=="ClockNorm":s=1./d
        if k=="ClockRate":s=1./(d+.35*losses.rms(y).detach())
        if k=="ClockTrim":s=1./(.33+d)
        if k=="ClockScale":s=1./losses.rms(y,.0001).clamp_min(.02)
        if k=="ClockL2":
            return .7*losses.fit_loss(p,y,q,net)+.3*(losses.rms(
                        (p-y).index_select(1,net.core)).square()/(d+.5)).mean()
        return losses.fit_loss(p*s,y*s,(torch.ones_like(d),),net)
    return losses.fit_loss(p,y,q,net)


def check():
    from . import source
    torch.set_num_threads(1)
    bank=source.make(None,None,None,None,"cpu",True)
    z=torch.cat([v[:3].flatten(0,1) for v in bank])
    x=z[:,:75]
    y=z[:,75:]*40.
    for k in TYPES:
        m=Reader(k,bank,width=96)
        p,q=m(x)
        z0=loss(p,y,q,m)
        assert torch.isfinite(z0)
        z0.backward()
        assert all(r.grad is not None and torch.isfinite(r.grad).all()for r in m.parameters())
        with torch.no_grad():
            a=Reader(k,None,width=96)
            a.load_state_dict(m.state_dict(),strict=True)
            torch.testing.assert_close(a(x)[0],p)
            if k=="ClockMean":continue
            a.double()
            v=x.double()
            scale=torch.logspace(-8.,4.,len(v),dtype=v.dtype)[:,None]
            left=a(v)[0]
            right=a(scale*(v+.568))[0]/scale
            torch.testing.assert_close(left,right,atol=1.e-7,rtol=1.e-6)
            assert not a(torch.ones_like(v))[0].count_nonzero()
    print("gauge checks",len(TYPES))
