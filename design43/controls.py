"""Independent comparators with access to the same four sensor programs."""
import torch
from torch import nn
from . import choice as X,aperture as A,designs as D,channel as H
from . import reference as V


class Dense(nn.Module):
    """A positional order model with the exact supplied spatial values."""
    def __init__(self,train,key):
        super().__init__()
        from span41 import order as O
        self.order=O.Order("OrderDense",None if train is None else V.bank(train))
        # Replace the strip head by an endpoint head.
        mod=self.order
        del mod.response,mod.loose
        self.aug=nn.Linear(24,768+768,bias=False)
        self.kind=key
        self.out=nn.Linear(768,16,bias=False)
        self.tags=nn.Linear(10,384)
        self.register_buffer("inverse",mod.enc.undo.index_select(1,mod.enc.core))
        core=V.guard.D.I.CORE
        take={int(v):i for i,v in enumerate(core)}
        self.register_buffer("restore",torch.tensor([[take[int(t)]for t in q]for q in self.inverse]))

    def forward(self,x,extra,actions):
        mod=self.order
        f,_,sign,unit=mod.enc(x)
        e,z=H.O.lift(f,mod.moments,mod.kind)
        obs=D.ratios(extra,unit,A.rms(x-x.mean(1,keepdim=True)))
        meta=actions[:,None].expand(-1,4,-1).to(f)
        delta=self.tags(torch.cat([obs[...,8:16].abs(),meta],-1))
        alpha,beta=self.aug(obs).chunk(2,-1)
        r,l=(mod.obs(z)+.83*alpha).chunk(2,-1)
        h=mod.trunk(mod.scale(e)+1.56*r.tanh()*l.tanh()+.8*delta)
        c,b=(mod.source(z)+.94*beta).chunk(2,-1)
        a,d,j=mod.poles(h).chunk(3,-1)
        mid=c*(a+.24)
        thru=mid+.54*d*mod.route(mid)
        end=thru+.38*mod.cross(thru)*a
        out=self.out(torch.cat([end,.58*(j+.17)*b],-1))
        parts=out.gather(2,self.restore[None].expand(len(h),-1,-1))*sign*unit[:,None]
        return parts.mean(1),parts,h.mean(1)


class Rival(X.Choice):
    def __init__(self,bank,name,action=None):
        nn.Module.__init__(self)
        self.sensor=D.Sensor()
        self.kind=name
        self.paired=16
        self.fixed=action
        self.channel=Dense(bank,name)
        e=self.sensor.enc
        self.policy=X.Policy(e.signed,e.even)
        self.risk=nn.Sequential(nn.Linear(384,128),nn.SiLU(),nn.Linear(128,2))


def create(key,bank):
    which=dict(DenseTime=0,DenseEdge=1,DenseMix=2,DenseSpace=3)
    if key=="DensePolicy"or key in which:
        return Rival(bank,key,which.get(key))
    raise KeyError(key)


def threshold(x,threshold=.37):
    # Slow exterior motion suggests spending both measurements on spatial
    # differences. Fast decorrelation favors completing the time history.
    d=A.rms(x[:,:8]-x[:,8:16])
    m=A.rms(x-x.mean(1,keepdim=True))
    return 3*(d<threshold*m).long().flatten()
