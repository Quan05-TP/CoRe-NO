"""Learn which observable directions transfer from exterior validation problems."""
import numpy as np
import torch
from torch import nn
from evolve import panel, net
from candidate.ensemble import _join
from latent import base
from . import modes


MAIN="Scope"
ABLATIONS=("Blind","TimeOnly","SpaceOnly","Scalar","Shuffle","Free")
CONTROLS=("RefFNO","RefUNet","RefConvGRU","RefWave","RefSet")
ARMS=(MAIN,)+ABLATIONS+CONTROLS


class Model(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        readout,energy,prec,det,probe=modes.banks()
        self.register_buffer("ids",torch.tensor(np.flatnonzero(panel.MASK)))
        self.register_buffer("energy",torch.tensor(energy,dtype=torch.float32))
        for name,a in (("prec",prec),("det",det),("probe",probe),("readout",readout)):
            if name in ("probe","readout"):
                a=np.ascontiguousarray(a.swapaxes(-1,-2).reshape(-1,75).T)
            self.register_buffer(name,torch.tensor(a,dtype=torch.float64))
        if arm in CONTROLS:
            self.net=net.build(arm[3:],panel.MASK)
            self.gain=nn.Parameter(torch.zeros(()))
        else:
            self.net=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    @torch.no_grad()
    def extract(self,x):
        z=x.flatten(2).index_select(2,self.ids).flatten(1).double()
        offset=z.mean(1,keepdim=True)
        z=z-offset
        e=(((z@self.prec)*z[None]).sum(2).T/74).clamp_min(1.e-15)
        ll=-.25*(self.det+74*e.log())
        w=ll.softmax(1)
        b=len(x)
        # [batch, law, endpoint, rank group, site]
        v=(z@self.readout).reshape(b,72,2,4,100)
        u=(z@self.probe).reshape(b,72,2,2,4,15)
        last=z[:,45:].reshape(b,2,15)
        truth=torch.stack([last.mean(1),last[:,1]-last[:,0]],1)[:,None,None,:,None,:]
        def norm(p):
            return p.square().mean(-1)
        noise=norm(truth)+.003
        residual=truth-u.sum(4,keepdim=True)
        # Signed marginal reduction in validation loss relative to deleting a band.
        reduction=(2.*(residual*u).mean(-1)+norm(u))/noise
        align=(u*truth).mean(-1)/((norm(u)+1.e-5)*noise).sqrt()
        variance=norm(u)/noise
        risk=(norm(residual)/noise).expand_as(align)
        error=(residual*u).mean(-1)/((norm(residual)+1.e-5)*(norm(u)+1.e-5)).sqrt()
        probes=torch.stack((reduction,align,variance,risk,error),-1)
        time,space=probes.unbind(2)
        if self.arm=="Shuffle":
            # Permute rank evidence within one example. Do not mix trajectories.
            time=time.roll(2,3)
            space=space.roll(2,3)
        if self.arm in ("Blind","SpaceOnly"):
            time=torch.zeros_like(time)
        if self.arm in ("Blind","TimeOnly"):
            space=torch.zeros_like(space)
        power=norm(v)
        expand=lambda a:a[:,:,None,None].expand_as(power)
        prior=torch.stack((power, self.energy[None].expand_as(power),
             expand(e.log()),expand(ll-ll.amax(1,keepdim=True)),expand(w),
             power/(power.sum(3,keepdim=True)+1.e-7)),-1)
        features=torch.cat((prior,time,space),-1).float().asinh()
        rapid=w[:,:32].sum(1,keepdim=True)
        strat=w[:,48:].sum(1,keepdim=True)
        scale=.84+.10*rapid-.15*strat
        speed=.70+.26*rapid+.23*strat
        m,d=v.unbind(2)
        avg=m.mean(-1,keepdim=True)
        m=avg+(m-avg)*scale[:,:,None,None]
        d=d*speed[:,:,None,None]
        return features,torch.stack((m,d),2),ll,offset

    def forward(self,x):
        features,v,ll,offset=self.extract(x)
        if self.arm in CONTROLS:
            y=(v.sum(3)*ll.softmax(1)[:,:,None,None]).sum(1)
            return _join(y[:,0]+offset,y[:,1]).float()+self.gain*self.net(x)
        p=self.net(features)
        if self.arm=="Scalar":
            p=p.mean(3,keepdim=True).expand_as(p)
        a,b=p.double().tanh().unbind(-1)
        weights=(ll[:,:,None,None]+1.8*a).softmax(1)
        gain=1.+(.65 if self.arm!="Free" else 2.)*b
        z=(weights[...,None]*gain[...,None]*v).sum((1,3))
        return _join(z[:,0]+offset,z[:,1]).float()


def build(arm,mask):
    if arm not in ARMS or not np.array_equal(mask,panel.MASK):
        raise ValueError(arm)
    return Model(arm)


def objective(p,y):
    return base.loss(p,y)
