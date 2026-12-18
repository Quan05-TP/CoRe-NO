"""Transport innovation gates on explicitly delayed, signed geometric paths."""
from pathlib import Path
import sys
import numpy as np
import torch
from candidate.ensemble import _join
from evolve import panel
from . import model,cone,train

ARMS=("Route","OffSite","OffTime","Shared","RefFNO","RefUNet","RefConvGRU")


class Delayed(model.Route):
    def __init__(self,arm):
        super().__init__(arm)
        taper,ring,pulses=cone._geometry()
        self.register_buffer("taper",torch.from_numpy(taper))
        self.register_buffer("wave",torch.from_numpy(ring))
        self.register_buffer("pulse",torch.from_numpy(np.asarray(pulses)))

    def forward(self,x):
        initial,shift,w,f,r=self.evidence(x)
        z=x.flatten(2).index_select(2,self.ids).double()-shift[:,:,None]
        step=z[:,1:]-z[:,:-1]
        level=z.flatten(1).std(1,unbiased=False,keepdim=True).clamp_min(1.e-12)
        activity=step.flatten(1).std(1,unbiased=False,keepdim=True)/level
        fast=w[:,:32].sum(1,keepdim=True)
        wave=w[:,32:48].sum(1,keepdim=True)
        flux=z[:,-1]*step[:,-1]/level
        prior=initial[:,1]*(fast+(1.-fast)*self.taper)
        remote=-.012*wave*activity*(z.mean(1)@self.wave)
        for j in range(2):
            mass=w[:,48+j*12:60+j*12].sum(1,keepdim=True)
            direction,recent,earlier=self.pulse[j].unbind(0)
            remote=remote+mass*(.08*(flux@direction)+.06*(step[:,-1]@recent+step[:,-2]@earlier))
        mid=initial[:,0]+shift
        d=prior+(1.-self.taper)*remote
        out=_join(mid,d).float()
        if self.arm in model.CONTROLS:
            return out+self.gain*self.net(x)
        gate=self.net(f).double().tanh()
        if self.arm=="Shared":
            gate=gate.mean(2,keepdim=True)
        source=r[...,None]*gate
        if self.arm=="OffSite":
            source=source.reshape(len(x),72,2,15,2).roll(7,3).flatten(2,3)
        if self.arm=="OffTime":
            source=source.roll(15,2)
        weighted=source*w[:,:,None,None]
        v=torch.einsum("blie,lien->ben",weighted,self.paths.reshape(72,30,2,100))
        remote_delta=weighted[:,32:48,:,1].sum(1).view(len(x),2,15)
        distant=(remote_delta[:,1]-.5*remote_delta[:,0])@self.wave
        for j in range(2):
            packet=weighted[:,48+j*12:60+j*12,:,1].sum(1)
            direction,recent,earlier=self.pulse[j].unbind(0)
            distant=distant+packet[:,:15]@earlier+packet[:,15:]@recent
        change=.22*(fast+(1.-fast)*self.taper)*v[:,1]+.12*(1.-self.taper)*distant
        return out+_join(.22*v[:,0],change).float()


def build(arm,mask):
    if arm not in ARMS or not np.array_equal(mask,panel.MASK):
        raise ValueError(arm)
    return Delayed(arm)


if __name__=="__main__":
    from . import hybrid
    train.run(Path(sys.argv[1]),"hybrid",int(sys.argv[2]),hybrid)
