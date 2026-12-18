"""Supplement using a common SpectralProbe initial forecast, fixed before H7 scoring."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from candidate import fit,paired
from candidate.ensemble import _join
from resolve import fair
from evolve import panel
from . import model,physical

ARMS=("Scope","Blind","Scalar","RefFNO","RefConvGRU","RefUNet")


class Local(model.Model):
    def __init__(self,arm):
        super().__init__(arm)
        sites=np.argwhere(panel.MASK)
        dest=np.indices((10,10)).reshape(2,-1).T+5
        delta=dest[None]-sites[:,None]
        radius=np.linalg.norm(delta,axis=-1)
        kernel=lambda r,m,w:np.exp(-.5*((r-m)/w)**2)
        maps=[kernel(radius,1.,.60),kernel(radius,1.,.39),kernel(radius,2.,.40)]
        for axis in (1,0):
            r=np.abs(delta[:,:,axis])
            sign=np.sign(delta[:,:,axis])
            side=kernel(delta[:,:,1-axis],0.,.6)
            col=kernel(r,1.,1.2)*side
            head=kernel(r,1.,.61)*side
            wake=kernel(r,2.,.65)*side
            maps.extend((col,sign*col,sign*head,.06*wake+.05*head))
        self.register_buffer("maps",torch.tensor(np.stack(maps),dtype=torch.float64))
        self.register_buffer("folds",torch.tensor(physical._folds(),dtype=torch.float64))

    @torch.no_grad()
    def prior(self,x,ll,offset,v):
        z=x.flatten(2).index_select(2,self.ids).flatten(1).double()-offset
        a=z.view(len(x),5,15)
        vel=a[:,1:]-a[:,:-1]
        acc=vel[:,1:]-vel[:,:-1]
        rms=lambda v:v.square().mean(1,keepdim=True)
        r=(z@self.folds).transpose(0,1).reshape(len(z),72,5,5,3)
        s=r[:,:,:,1:]-r[:,:,:,:-1]
        errors=r.square().mean((2,3,4))+.05*rms(z)
        change=s.square().mean((2,3,4))+.05*rms(vel.flatten(1))
        log=ll-.5*(errors.clamp_min(1.e-15).log()+change.clamp_min(1.e-15).log())
        w=log.softmax(1)
        u=a[:,-1]
        dv=vel[:,-1]
        level=rms(z).sqrt().clamp_min(1.e-12)
        activity=vel.flatten(1).std(1,keepdim=True,unbiased=False)/level
        wave=w[:,32:48].sum(1,keepdim=True)
        m=wave*((.08*(u-a[:,0])+.04*u)@self.maps[0])
        d=wave*(.05*(acc[:,-1]+2*acc[:,0])@(self.maps[1]-self.maps[2])
              -.15*activity.clamp(.08,.45)*(a.mean(1)@self.maps[1]))
        med=z.sort(1).values[:,37:38]
        for i in range(2):
            mass=w[:,48+i*12:60+i*12].sum(1,keepdim=True)
            col,colsign,headsign,wake=self.maps[3+4*i:7+4*i].unbind(0)
            m=m+mass*((.15*u+.10*dv)@col+.05*(u*u/level-level)@colsign+.35*med)
            d=d+mass*(.08*(u*dv/level)@headsign-.08*activity.clamp(.1,.75)*(u@col)+acc[:,-1]@wake)
        def factors(prob):
            rapid=prob[:,:32].sum(1)
            strat=prob[:,48:].sum(1)
            return torch.stack((.84+.10*rapid-.15*strat,.70+.26*rapid+.23*strat),1)
        factor=factors(w)/factors(ll.softmax(1))
        center=v[:,:,0].mean(-1,keepdim=True)
        bias=torch.stack((center,torch.zeros_like(center)),2)
        v=bias+(v-bias)*factor[:,None,:,None,None]
        return log,v,torch.stack((m,d),1)

    def forward(self,x):
        f,v,ll,offset=self.extract(x)
        ll,v,correction=self.prior(x,ll,offset,v)
        if self.arm in model.CONTROLS:
            z=correction+(v.sum(3)*ll.softmax(1)[:,:,None,None]).sum(1)
            return _join(z[:,0]+offset,z[:,1]).float()+self.gain*self.net(x)
        p=self.net(f)
        if self.arm=="Scalar":
            p=p.mean(3,keepdim=True)
        a,b=p.double().tanh().unbind(-1)
        # Temper deviations from the local prior. Adjust observable components only.
        weights=(ll[:,:,None,None]+a).softmax(1)
        z=correction+(weights[...,None]*(1.+.33*b[...,None])*v).sum((1,3))
        return _join(z[:,0]+offset,z[:,1]).float()


def build(arm,mask):
    if arm not in ARMS or not np.array_equal(mask,panel.MASK):
        raise ValueError(arm)
    return Local(arm)


if __name__=="__main__":
    b=Path(sys.argv[1])
    loader=SimpleNamespace(source_data=paired.augment,joint=fair.joint,choose=fair.choose,
            common=fair.common,signed=fair.signed,__name__="local",__file__=__file__)
    with patch.multiple(fit,ARMS=ARMS,build=build,objective=model.objective,
                        fair=loader,ensemble=model):
        fit.work(b/"public",b/"local",int(sys.argv[2]))
