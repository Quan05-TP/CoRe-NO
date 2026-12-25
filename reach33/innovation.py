"""Predict a withheld wavefront and condition a hidden response on its error.

This file is for development. In particular no target archive supplies
the covariance of the exterior innovations or their spatial coupling.
"""
import math
import numpy as np
import torch
from torch import nn
from aperture32 import data as D
from continuum25 import channels as C
from escape30 import innovation as V, response as E

STYLES=("Direct","Prior","Free","Transport","NoDistance","NoClock",
        "Diagonal","Uncoupled","Plain","Frozen","NoResidual","NoSource")


def geometry():
    rows=D.GRID[D.FIXED]
    idx={tuple(v):i for i,v in enumerate(rows)}
    keep=np.array([idx[i,j,0]for j in (4,15)for i in range(8,12)])
    last=np.array([idx[i,j,-1]for j in (4,15)for i in range(8,12)])
    past=np.arange(75)
    past[keep]=last
    assert len(set(past))==67 and not set(keep)&set(past)
    perm=E.tables(D.C.A.MODE)
    probes=perm["index"][:,keep]
    assert all(set(row)==set(keep)for row in probes)
    reference=perm["index"][:,last]
    assert all(set(row)==set(last)for row in reference)
    return dict(past=past,probe=probes,ref=reference,undo=perm["undo"],
                core=perm["core"],flip=perm["flip"],mask=perm["mask"])


def rms(x,minval=1.e-12):
    return x.square().mean(-1,keepdim=True).clamp_min(minval).sqrt()


class Encode(nn.Module):
    def __init__(self,data,full=False):
        super().__init__()
        self.full=full
        for k,v in geometry().items():
            self.register_buffer(k,torch.as_tensor(v,dtype=torch.long if v.dtype.kind in "iu" else torch.float32))
        a,b,c=V.basis(D.C.A.MODE)
        for k,v in zip(("ends","lv","lift"),(a,b,c)):self.register_buffer(k,v)
        self.register_buffer("white",self.whiten(data))

    def features(self,x):
        # For the two-stage models the eight current samples never
        # enter a summary, normalization or whitening in the first stage.
        a=x if self.full else x.index_select(1,self.past)
        v,d,r,s=V.normalize(a,self.ends,self.lv.to(a),self.lift.to(a))
        t=(s*r).clamp_min(1.e-10)
        m=a.mean(1,keepdim=True)
        prop=(20.*(m-.25)).sigmoid()
        sign=1.-2.*prop[:,None]*self.flip
        z=torch.cat([v,d],2)*sign
        recent=rms((a[:,:8]-a[:,8:16])/t)
        stats=torch.cat([r,r.clamp_min(1.e-14).log().clamp(-12.,3.),r.sqrt(),prop,
                         (m-.5*prop)/s.clamp_min(1.e-10),
                         s.clamp_min(1.e-14).log().clamp(-15.,5.),recent,m],1)
        return z,stats.clamp(-16.,16.),sign,t

    @torch.no_grad()
    def whiten(self,data):
        if data is None:return torch.zeros(168,168)
        self.to(data[0].device)
        cov=torch.zeros(168,168,device=self.past.device,dtype=torch.float64)
        n=0
        for rows in data:
            for group in rows[:65536].split(4096):
                v=self.features(group[:,0,:75].double())[0].reshape(-1,168)
                cov.add_(v.T@v)
                n+=len(v)
        eig,u=torch.linalg.eigh(cov/n)
        return ((u*(eig.clamp_min(0.)+.003).rsqrt())@u.T).float()

    def forward(self,x):
        v,stats,sign,t=self.features(x)
        z=v@self.white
        f=torch.cat([v,z,self.mask.expand(len(v),-1,-1),
                     stats[:,None].expand(-1,4,-1),rms(v),rms(z),rms(v[:,:,:84]),
                     (v[:,:,:84]*v[:,:,84:]).mean(2,keepdim=True)],2)
        dy=x.index_select(1,self.probe.flatten())-x.index_select(1,self.ref.flatten())
        u=dy.reshape(-1,4,8)*sign/t[:,None]
        return f,u,sign,t


class Propagation(nn.Module):
    """Map independent innovations to the field at different travel times."""
    def __init__(self,style,w,modes=32):
        super().__init__()
        self.style=style
        self.modes=modes
        self.coupling=nn.Linear(w,modes*(8+5))
        self.mix=nn.Linear(2*modes,4,bias=False)
        s=torch.linspace(.03,1.,modes)
        self.register_buffer("knots",(.04+1.9*s.square())[None,None])
        self.register_buffer("depth",torch.arange(1.,11.)[None,None,None,:,None])
        self.register_buffer("lag",torch.arange(-1.,3.)[None,None,:,None,None])

    def forward(self,h,u):
        arg=self.coupling(h).reshape(len(h),4,self.modes,13)
        # The map from whitened innovation to the modal amplitude
        # depends on 67 values. It cannot inspect the eight actuals.
        b=(arg[...,:8]*u[:,:,None]).sum(-1)/math.sqrt(8.)
        p,q,dk,dt,atten=arg[...,8:].unbind(-1)
        k=self.knots*(1.+.85*dk.tanh())
        f=self.knots*(1.+.85*dt.tanh())
        if self.style=="NoDistance":k=k*0.
        if self.style=="NoClock":f=f*0.
        if self.style=="Frozen":
            k=0.*k+self.knots
            f=0.*f+self.knots
        distance=self.depth
        angle=distance*k[:,:,None,None]-self.lag*f[:,:,None,None]
        damp=(-distance*(.33*(atten-1.8).sigmoid())[:,:,None,None]).exp()
        c,s=angle.cos(),angle.sin()
        a=(b*p)[:,:,None,None]
        r=(b*q)[:,:,None,None]
        wave=torch.cat(((c*a-s*r)*damp,(c*r+s*a)*damp),-1)
        return self.mix(wave).transpose(-1,-2).flatten(2)


class Net(nn.Module):
    def __init__(self,style,data=None,w=384):
        super().__init__()
        assert style in STYLES
        self.style=style
        self.map=Encode(data,style=="Direct")
        self.read=nn.Sequential(nn.Linear(432,w),*(C.Unit(w)for _ in range(4)),nn.LayerNorm(w))
        self.prior=nn.Sequential(nn.Linear(w,w*2),nn.SiLU(),nn.Linear(w*2,160))
        if style not in ("Direct","Prior"):
            self.front=nn.Linear(w,8+8+64)
            self.register_buffer("lower",torch.ones(8,8).tril(-1))
            if style not in ("Plain","Free"):self.wave=Propagation(style,w)
            if style!="NoResidual":
                self.update=nn.Sequential(nn.Linear(w+16,w),C.Unit(w),nn.LayerNorm(w),
                                          nn.Linear(w,2*w),nn.SiLU(),nn.Linear(2*w,160))
            if style in ("Free","Plain"):
                self.free=nn.Sequential(nn.Linear(w,320),nn.SiLU(),nn.Linear(320,160*8))
        # Detached estimates of useful signal and risk of using the update.
        self.conf=nn.Sequential(nn.Linear(w+48,192),nn.SiLU(),nn.Linear(192,4))

    def forward(self,x):
        f,obs,sign,t=self.map(x)
        h=self.read(f)
        prior=self.prior(h)
        correction=0.
        nll=torch.zeros_like(t)
        norm=torch.zeros_like(t)
        z=torch.zeros_like(obs)
        if self.style not in ("Direct","Prior"):
            theta=self.front(h)
            predicted=theta[:,:,:8]
            diag=.04+nn.functional.softplus(theta[:,:,8:16]+.8)
            e=obs-predicted
            off=theta[:,:,16:].reshape(-1,4,8,8)*self.lower
            if self.style=="Diagonal":off=off*0.
            z=(e*diag+(off@e.unsqueeze(-1)).squeeze(-1))
            nll=(.5*z.square()-diag.log()).mean((1,2))[:,None]
            norm=rms(z.flatten(1))
            # Diagnostic likelihood remains a proper Gaussian score even
            # when the forecast head does not backpropagate into it.
            z=z.detach()
            if self.style in ("NoSource","Plain"):z=obs
            if self.style=="Uncoupled":z=0.*z
            b=4.*(z*.25).tanh()
            if self.style in ("Free","Plain"):
                dyn=self.free(h).reshape(-1,4,160,8)
                correction=(dyn@b.unsqueeze(-1)).squeeze(-1)*.32
            else:correction=self.wave(h,b)
            if self.style!="NoResidual":
                r=self.update(torch.cat([h,b,b.square()],2))
                correction=correction+r
        scale=40.*t
        def restore(p):
            p=p.gather(2,self.map.undo[None].expand(len(x),-1,-1))
            return p*sign*scale[:,None]
        field=restore(prior+correction)
        center=field.mean(1)
        base=restore(prior).mean(1)
        core=field.detach().index_select(2,self.map.core)
        m=core.mean(1)
        a=base.detach().index_select(1,self.map.core)
        confidence=self.conf(torch.cat((h.detach().mean(1),m,a,
                              (core-m[:,None]).square().mean(1)),1))
        return center,(base,field,scale,nll,confidence,norm)


def loss(p,y,q,model):
    base,view,scale,nll,confidence,norm=q
    cols=model.map.core
    f=lambda a:a.index_select(-1,cols)
    d=(p-y)
    err=rms(f(d),.00002)
    prior=rms(f(base-y),.00002)
    ref=rms(f(y),.00002)
    weight=(.01+rms(y)).rsqrt().clamp(.25,5.)
    value=err+.28*rms(d,.00004)+.1*rms(view-y[:,None],.0001).mean(1)
    if model.style not in ("Direct","Prior"):
        value=value+.16*prior
    relative=scale.clamp_min(.05)
    target=torch.cat([err<ref,err<prior,2.*err<ref,2.*err<prior],1).float()
    cal=nn.functional.binary_cross_entropy_with_logits(confidence,target)
    return .6*(weight*value).mean()+.4*(value/relative).mean()+.044*nll.mean()+.03*cal
