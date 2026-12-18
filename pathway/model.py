"""Learn a correction at the origin of each signed innovation, then propagate it."""
import numpy as np
import torch
from torch import nn
from candidate.ensemble import _join
from subspace import local
from evolve import panel,net
from . import bridge

CONTROLS=("RefWave","RefSet","RefFNO","RefUNet","RefConvGRU")
ARMS=("Route","OffSite","OffTime","Shared","NoPath","Direct")+CONTROLS


class Route(local.Local):
    def __init__(self,arm):
        # Reuse H7's transport correction and five-way exterior evidence only.
        super().__init__("Scope")
        del self.readout,self.probe,self.energy
        self.arm=arm
        data=bridge.bank()
        for name,a in zip(("joint","prec","det","errors","paths","noise"),data):
            self.register_buffer(name,torch.tensor(a,dtype=torch.float64))
        # Squared norm of the same transfer row at interior sites and at the core.
        v=data[4].reshape(72,30,2,10,10)
        power=np.stack([np.mean(v*v,axis=(-1,-2)),
            np.mean(v[:,:,:,3:7,3:7]**2,axis=(-1,-2))],-1)
        self.register_buffer("profile",torch.from_numpy(np.log1p(power*1000).reshape(72,30,4)))
        if arm in CONTROLS:
            self.net=net.build(arm[3:],panel.MASK)
            self.gain=nn.Parameter(torch.zeros(()))
        else:
            self.net=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    @torch.no_grad()
    def evidence(self,x):
        z=x.flatten(2).index_select(2,self.ids).flatten(1).double()
        shift=z.mean(1,keepdim=True)
        z=z-shift
        b=len(x)
        variance=(((z@self.prec)*z[None]).sum(2).T/74).clamp_min(1.e-15)
        logit=-.25*(self.det+74*variance.log())
        prob=logit.softmax(1)
        values=(z@self.joint).transpose(0,1).reshape(b,72,2,100)
        m,d=values.unbind(2)
        rapid=prob[:,:32].sum(1,keepdim=True)
        strat=prob[:,48:].sum(1,keepdim=True)
        levels=m.mean(-1,keepdim=True)
        m=levels+(m-levels)*(.84+.1*rapid-.15*strat)[:,:,None]
        d=d*(.70+.26*rapid+.23*strat)[:,:,None]
        ll,v,fix=self.prior(x,logit,shift,torch.stack((m,d),2).unsqueeze(3))
        w=ll.softmax(1)
        origin=fix+(w[:,:,None,None]*v.squeeze(3)).sum(1)
        residual=(z@self.errors).transpose(0,1)
        sd=(variance[:,:,None]*self.noise).clamp_min(1.e-9).sqrt()
        normalized=residual/sd
        x0=z[:,15:45]
        x1=z[:,30:60]
        x2=z[:,45:]
        # Index j is the exact site and time of its correction.
        expand=lambda u:u[:,None,:].expand_as(residual)
        perlaw=lambda u:u[:,:,None].expand_as(residual)
        dv=expand(x2-x1)
        acc=expand(x2-2*x1+x0)
        u=expand(x2)
        projection=(w[:,:,None]*residual).sum(1,keepdim=True)
        feat=torch.stack((normalized,normalized.abs(),sd.log(),residual-projection,
            dv,acc,u,u*dv,normalized*dv,normalized*acc,perlaw(w),
            perlaw(ll-ll.amax(1,keepdim=True))),-1)
        f=torch.cat((feat,self.profile[None].expand(b,-1,-1,-1)),3).float().asinh()
        return origin,shift,w,f,residual

    def forward(self,x):
        initial,shift,w,f,r=self.evidence(x)
        y=_join(initial[:,0]+shift,initial[:,1]).float()
        if self.arm in CONTROLS:
            return y+self.gain*self.net(x)
        if self.arm=="NoPath":
            f=torch.cat((f[...,:12],torch.zeros_like(f[...,12:])),3)
        a=self.net(f).double().tanh()
        if self.arm=="Shared":
            a=a.mean(2,keepdim=True)
        signal=r[...,None]*a
        if self.arm=="Direct":
            signal=a*.1
        if self.arm=="OffSite":
            signal=signal.reshape(len(x),72,2,15,2).roll(7,3).flatten(2,3)
        if self.arm=="OffTime":
            signal=signal.roll(15,2)
        # A path can change sign across target pixels. Moving a scalar to
        # another row therefore changes its direction, not just its magnitude.
        path=self.paths.reshape(72,30,2,100)
        delta=torch.einsum("blie,lien->ben",signal*w[:,:,None,None],path)
        return y+.22*_join(delta[:,0],delta[:,1]).float()


def build(arm,mask):
    if arm not in ARMS or not np.array_equal(mask,panel.MASK):
        raise ValueError(arm)
    return Route(arm)
