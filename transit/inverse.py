"""Estimate a local dispersion relation and recover observable wave packets."""
from pathlib import Path
import sys
import torch
import numpy as np
from torch import nn
from evolve import panel
from candidate.ensemble import _join
from pathway.model import Route
from . import train,model

CHECKS=("Static","Blind","Reverse","Diagonal")
ARMS=("Flow",)+CHECKS+("RefFNO","RefUNet","RefConvGRU")


def solve(h,d,values,diagonal=False):
    # y = H a + noise, a ~ N(0,I). Fixed differentiable inverse iterations
    # avoid host synchronizations inside a CUDA graph.
    ht=h.transpose(1,2)
    gram=ht@h
    eye=torch.diag_embed(torch.ones_like(gram[:,:,0]))
    mat=gram+.6*eye
    if diagonal:
        inv=eye/torch.diagonal(mat,dim1=1,dim2=2)[:,:,None]
    else:
        inv=eye/mat.abs().sum(2,keepdim=True).amax(1,keepdim=True)
        for _ in range(11):
            inv=inv@(2*eye-mat@inv)
    weights=inv@ht
    a=weights@values[:,:,None]
    prediction=(d@a).squeeze(2)
    # Exact fraction for a non-iterative solve, approximate here.
    capture=((d@(weights@h))*d).sum(2)/d.square().sum(2).clamp_min(1.e-7)
    return prediction,capture.clamp(0.,1.)


class Inverse(Route):
    def __init__(self,arm):
        super().__init__(arm if arm.startswith("Ref") else "Route")
        self.arm=arm
        if arm.startswith("Ref"):
            return
        del self.net
        _,s,c=model.geometry()
        self.register_buffer("sites",torch.tensor(s,dtype=torch.float32))
        self.register_buffer("dest",torch.tensor(c,dtype=torch.float32))
        self.law=nn.Sequential(nn.Linear(45,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,16*5))
        self.scale=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.scale[-1].weight)
        nn.init.zeros_(self.scale[-1].bias)

    def transport(self,z,inspect=False):
        a=z[:,:3].flatten(1)
        a=a-a.mean(1,keepdim=True)
        u=a/a.square().mean(1,keepdim=True).clamp_min(1.e-10).sqrt()
        raw=self.law(torch.zeros_like(u) if self.arm=="Static" else u).reshape(len(z),16,5)
        k=raw[:,:,:2].tanh()*np.pi
        omega=raw[:,:,2].tanh()*np.pi
        decay=-.4*raw[:,:,3].sigmoid()
        amp=.5*raw[:,:,4].sigmoid()
        def waves(phase,t):
            return torch.cat((phase.cos()*(amp*(decay*t).exp())[:,None],
                              phase.sin()*(amp*(decay*t).exp())[:,None]),2)
        spatial=self.sites@k.transpose(1,2)
        h=torch.cat([waves(spatial-j*omega[:,None],j) for j in range(4)],1)
        sign=-1. if self.arm=="Reverse" else 1.
        target_phase=self.dest@k.transpose(1,2)-(3.+2.*sign)*omega[:,None]
        d=waves(target_phase,5)
        diff=z[:,1:]-z[:,:-1]
        v=diff/diff[:,:2].square().mean((1,2),keepdim=True).clamp_min(1.e-9).sqrt()
        obs=v.flatten(1)
        diag=self.arm=="Diagonal"
        probe,_=solve(h[:,:30],h[:,30:],obs[:,:30],diag)
        goal=obs[:,30:]
        err=(goal-probe).square().mean(1)/(.1+goal.square().mean(1))
        y,rho=solve(h,d,obs,diag)
        if self.arm=="Blind":
            rho=torch.ones_like(rho)
        align=(goal*probe).mean(1)/((.01+goal.square().mean(1))*(.01+probe.square().mean(1))).sqrt()
        features=torch.stack((align,err,amp.mean(1),omega.square().mean(1)),1)
        gain=self.scale(features.asinh()).tanh()
        result=.4*rho*y*gain*diff[:,:2].square().mean((1,2)).clamp_min(1.e-9).sqrt()[:,None]
        if inspect:
            return probe.reshape(-1,2,15),goal.reshape(-1,2,15),rho,k,omega,result
        return _join(result*0.,result),err.mean()

    def forward(self,x):
        initial,shift,*_=self.evidence(x)
        prior=_join(initial[:,0]+shift,initial[:,1]).float()
        if self.arm.startswith("Ref"):
            return prior+self.gain*self.net(x)
        z=x.flatten(2).index_select(2,self.ids)
        update,loss=self.transport(z)
        p=prior+update
        return (p,loss) if self.training else p


def build(arm,mask):
    if arm not in ARMS or not np.array_equal(mask,panel.MASK):
        raise ValueError(arm)
    return Inverse(arm)


if __name__=="__main__":
    from . import inverse
    train.run(Path(sys.argv[1]),"source",int(sys.argv[2]),inverse)
