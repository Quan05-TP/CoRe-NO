"""Expose two nested sigma-fields within a 75-entry history.

A forecast optimized in Euclidean distance has zero conditional
mean *unit residual*, except at atoms. Revealing a final observation
changes that direction. We learn to pull an actual exterior innovation
into that direction, and remove the conditional drift before applying
it as a low-dimensional correction. The correction only sees the
new values through the chosen expansion. Use full readers as controls.
"""
import math
import numpy as np
import torch
from torch import nn
from reach33 import innovation as I
from continuum25 import channels as C
from . import chain,losses

TYPES=("Score","ScoreWide","TransportOnly","NoQuadratic","Uncentered","NoScore",
       "NoProbe","InnovationOnly","ScoreFree","NoCross","DirectPlus","EqualCost",
       "Adaptive","NoGradient","Reorder","OnlyOuter","SmallScore",
       "OneStep","NoLift","Cubic")
PILOT=("Score","NoScore","Uncentered","NoQuadratic","DirectPlus","NoCross",
       "ScoreWide","NoGradient","ScoreFree","InnovationOnly","Adaptive",
       "NoLift","Cubic","NoProbe","OneStep","Reorder","OnlyOuter","SmallScore")


def rms(x,floor=1.e-7):
    return x.square().mean(-1,keepdim=True).clamp_min(floor).sqrt()


def dct():
    v=np.arange(4)
    b=np.cos(np.pi/4*v[:,None]*(v+.5))
    b/=np.linalg.norm(b,axis=1,keepdims=True)
    return torch.tensor(np.kron(np.eye(2),b),dtype=torch.float32)


def expansion(x,second=True,cubic=False):
    # In the standardized Gaussian reference these are mutually
    # orthonormal and have zero mean for any fixed exterior past.
    u=x.unflatten(-1,(2,4))
    h=(u.square()-1.)*(2.**-.5)
    pair=u[...,0,:]*u[...,1,:]
    diag=u[...,::2]*u[...,1::2]
    if not second:return x
    basis=[x,h.flatten(-2),pair,diag.flatten(-2)]
    if cubic:basis.append((x.square()-3.)*x/math.sqrt(6.))
    return torch.cat(basis,-1)


class Reader(nn.Module):
    def __init__(self,k,data=None,width=None):
        super().__init__()
        assert k in TYPES
        self.k=k
        w=width or (512 if k=="ScoreWide"else 256 if k=="SmallScore"else 384)
        self.full=k in ("DirectPlus","EqualCost")
        self.older=k=="OnlyOuter"
        self.open=not (self.older or self.full)
        self.second=k!="NoQuadratic"
        self.third=k=="Cubic"
        self.m=8 if not self.second else 32 if self.third else 24
        self.obs=I.Encode(data,self.full)
        self.register_buffer("core",self.obs.core.clone())
        u=I.E.tables(chain.MODE)["inner"]
        self.register_buffer("undo16",torch.as_tensor(u,dtype=torch.long))
        self.register_buffer("dct",dct())
        self.register_buffer("lower",torch.ones(8,8).tril(-1))
        a,_=chain.analysis()
        self.register_buffer("basis",a)
        self.register_buffer("pair",torch.arange(64).view(32,2).T.flatten().contiguous())
        self.inp=nn.Linear(432,w)
        if k!="NoLift":self.lift=nn.Linear(128,w,bias=False)
        self.body=nn.Sequential(*(C.Unit(w)for _ in range(4 if k=="EqualCost"else 3)),nn.LayerNorm(w))
        self.prior=nn.Sequential(nn.Linear(w,2*w),nn.SiLU(),nn.Linear(2*w,160))
        if self.open:
            self.density=nn.Linear(w,8+8+64)
            if k not in ("Uncentered","InnovationOnly"):
                self.mean=nn.Linear(w,self.m)
            self.rank=128
            self.transport=nn.Linear(w,self.rank)
            self.support=nn.Linear(self.m,self.rank,bias=False)
            self.decode=nn.Linear(self.rank,160,bias=False)
            if k not in ("TransportOnly","OneStep","InnovationOnly"):
                self.adapt=nn.Sequential(nn.Linear(w+self.m,w),C.Unit(w),nn.LayerNorm(w),
                               nn.Linear(w,2*w),nn.SiLU(),nn.Linear(2*w,160))
            self.dir=nn.Linear(self.rank,16,bias=False)
        self.angle=True
        self.probe=False

    def encode(self,x):
        f,obs,sign,t=self.obs(x)
        v=self.inp(f)
        if self.k!="NoLift":
            a,b=(f[...,84:168]@self.basis).chunk(2,-1)
            a,b=a.index_select(-1,self.pair),b.index_select(-1,self.pair)
            r,s=chain.cross(a,b)
            v=v+.60*self.lift(torch.cat((r,s,.27*a),-1).clamp(-3.,3.))
        return self.body(v),obs,sign,t

    def innovation(self,h,obs):
        k=self.k
        q=self.density(h)
        mean=q[:,:,:8]
        diag=.02+nn.functional.softplus(q[:,:,8:16]+.68)
        prec=q[:,:,16:].unflatten(-1,(8,8))*self.lower
        u=obs@self.dct.T
        e=u-mean
        z=diag*e+(prec@e.unsqueeze(-1)).squeeze(-1)
        nll=(.5*z.square()-diag.log()).mean()
        if k in ("NoProbe","ScoreFree"):z=u
        if k=="Reorder":z=z.roll(2,-1)
        if k!="Adaptive":z=z.detach()
        raw=expansion(3.5*(z/3.5).tanh(),self.second,self.third)
        loss=nll*0.
        if hasattr(self,"mean"):
            m=self.mean(h)
            loss=(raw.detach()-m).square().mean()
            raw=raw-m.detach()
        gate=self.transport(h)
        if k=="NoCross":gate=0.*gate+1.
        return gate*self.support(raw),raw,nll,loss,z.detach().square().mean((1,2))

    def forward(self,x):
        h,obs,sign,t=self.encode(x)
        prior=self.prior(h)
        def align(v):
            return v.gather(2,self.obs.undo[None].expand(len(x),-1,-1))*sign
        unit=t*40.
        actions=align(prior)
        base=actions.mean(1)*unit
        if not self.open:return base,(unit,)
        v,r,nll,mass,miss=self.innovation(h,obs)
        direct=self.decode(v)
        extra=0.
        if hasattr(self,"adapt"):extra=self.adapt(torch.cat([h,r],-1))
        if self.k=="ScoreFree":direct=0.*direct
        q=align(direct+extra)
        full=(actions+q)*unit[:,None]
        pred=full.mean(1)
        d=self.dir(v).gather(2,self.undo16[None].expand(len(x),-1,-1)).mul(sign).mean(1)
        return pred,(unit,base,full,nll,mass,d,miss)

def loss(p,y,q,net):
    main=losses.fit_loss(p,y,q,net)
    if not net.open:return main
    d,base,views,nll,mass,direction,miss=q
    cols=net.core
    e=(y-base).index_select(1,cols)
    scale=.45+.55/d.clamp_min(.03)
    a=e.detach()/rms(e.detach())
    score=(direction-a).square().mean()
    # Matched direct and no-score readers use the same main objective.
    delta=(p-base.detach()).index_select(1,cols)
    orient=(direction.detach()*delta).mean(1,keepdim=True)
    residual=(rms(direction.detach())*rms(delta)).clamp_min(.0002)
    guide=(rms(e.detach())*scale*(1.-orient/residual)).mean()
    aux=(rms(e,.000015)*scale).mean()
    var=(rms(views-y[:,None],.00008).mean(1)*scale).mean()
    prob=.048*nll+.044*mass
    if net.k=="NoProbe":prob=prob*0.
    reg=.083*score+.024*guide
    if net.k in ("NoScore","ScoreFree","InnovationOnly"):reg=reg*0.
    if net.k=="NoGradient":reg=.083*score
    return main+.18*aux+.07*var+reg+prob


def check():
    from . import source
    torch.set_num_threads(1)
    torch.manual_seed(29129)
    bank=source.make(None,None,None,None,"cpu",True)
    x=torch.cat([v[:2].flatten(0,1) for v in bank])
    z=x[:,:75]
    y=x[:,75:]*40.
    for k in TYPES:
        model=Reader(k,bank,width=128)
        a,q=model(z)
        t=loss(a,y,q,model)
        assert torch.isfinite(t)
        t.backward()
        for name,u in model.named_parameters():
            assert u.grad is not None and torch.isfinite(u.grad).all(),(k,name)
        with torch.no_grad():
            assert a.shape==y.shape
            rec=Reader(k,None,width=128)
            rec.load_state_dict(model.state_dict())
            torch.testing.assert_close(rec(z[:1])[0],a[:1],rtol=.0002,atol=.00008)
            if model.open:
                v=z.clone()
                v[:,model.obs.probe[0]]+=6.
                p,r=model(v)
                torch.testing.assert_close(q[1],r[1],rtol=0.,atol=0.)
                assert (a-p).abs().max()>.00005
    u=torch.randn(200000,8)
    for third in (False,True):
        d=expansion(u,True,third)
        cov=d.T@d/len(d)
        assert (cov-torch.eye(len(cov))).abs().max()<.053
        assert d.mean(0).abs().max()<.016
    print("checked",len(TYPES),flush=True)
