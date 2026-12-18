"""Learn a local stencil, test it on exterior trajectories, compose it across scales."""
from pathlib import Path
import sys
import torch
from torch import nn
import numpy as np
from candidate.ensemble import _join
from evolve import panel
from pathway.model import Route
from . import train

CHECKS=("Static","Single","Blind","Reverse","Fine")
ARMS=("Flow",)+CHECKS+("NoProbe","RefFNO","RefUNet","RefConvGRU")


def shifts():
    # Each transition is a convex combination of nine integer translations.
    # Use zero padding, so that a packet cannot jump from one side to the other.
    a=np.indices((16,16)).reshape(2,-1)
    delta=np.indices((3,3)).reshape(2,-1)-1
    mats=[]
    for step in (1,2):
        src=a[:,None]-step*delta[:,:,None]
        valid=np.all((src>=0)&(src<16),axis=0)
        mats.append(np.where(valid,src[0]*16+src[1],256))
    return np.stack(mats)


class Relay(Route):
    def __init__(self,arm):
        super().__init__(arm if arm.startswith("Ref") else "Route")
        self.arm=arm
        if arm.startswith("Ref"):
            return
        del self.net
        sites=np.argwhere(panel.MASK)-2
        obs=sites[:,0]*16+sites[:,1]
        grid=np.arange(256).reshape(16,16)[3:13,3:13].ravel()
        for name,a in (("obs",obs),("grid",grid),("steps",shifts())):
            self.register_buffer(name,torch.tensor(a,dtype=torch.long))
        self.register_buffer("inject",torch.tensor(np.eye(256)[obs],dtype=torch.float32))
        # Separate packets distinguish positive and negative, slow and fast motion.
        self.channels=6
        self.context=nn.Sequential(nn.Linear(45,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                                   nn.Linear(64,self.channels*14))
        self.gate=nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def step(self,v,w,scale):
        # [B, channels, sites] -> local transition on the same grid
        shift=self.steps[scale].flatten()
        u=torch.nn.functional.pad(v,(0,1)).index_select(-1,shift)
        return (u.reshape(len(v),self.channels,9,256)*w[:,:,:,None]).sum(2)

    def transport(self,z,inspect=False):
        prefix=z[:,:3].flatten(1)
        u=prefix-prefix.mean(1,keepdim=True)
        u=u/u.square().mean(1,keepdim=True).clamp_min(1.e-10).sqrt()
        if self.arm=="Static":
            u=torch.zeros_like(u)
        params=self.context(u).reshape(len(z),self.channels,14)
        kernel=(params[:,:,:9]*2).softmax(2)
        mix=params[:,:,9:].tanh()
        dv=z[:,1:]-z[:,:-1]
        vel=dv/dv[:,:2].square().mean((1,2),keepdim=True).clamp_min(1.e-9).sqrt()
        def launch(a,b):
            return (vel[:,a,None,:]+mix[:,:,0,None]*vel[:,b,None,:])@self.inject
        def hop(v,w):
            near=self.step(v,w,0)
            if self.arm=="Fine":
                return near
            far=self.step(v,w,1)
            gate=.5+.5*mix[:,:,1,None]
            return near*gate+far*(1.-gate)
        # Three local substeps per observation interval.
        def tick(v,w):
            for _ in range(3):
                v=hop(v,w)
            return v
        v=launch(1,0)
        probe=tick(v,kernel)
        next_probe=tick(probe,kernel)
        gain=mix[:,:,2,None,None]
        forecast=torch.stack((probe,next_probe),2).index_select(3,self.obs)*gain*5.
        observed=vel[:,None,2:]
        pred=forecast.sum(1)
        loss=((pred-observed[:,0]).square().mean((1,2))/(.1+observed[:,0].square().mean((1,2)))).mean()
        norm=lambda a:a.square().mean((2,3))
        align=(forecast*observed).mean((2,3))
        fit=align/((norm(forecast)+.0001)*(norm(observed)+.01)).sqrt()
        support=fit.relu()
        if self.arm=="Blind":
            support=torch.ones_like(fit)
            fit=align=torch.zeros_like(fit)
        if self.arm=="Reverse":
            kernel=kernel.flip(2)
        h=launch(3,2)
        one=tick(h,kernel)
        two=one if self.arm=="Single" else tick(one,kernel)
        feats=torch.cat((mix,torch.stack((align,fit,support),2)),2)
        w=self.gate(feats.asinh()).tanh()*(.02+.98*support[...,None])
        scale=(dv.square().mean((1,2))+1.e-6).sqrt()[:,None]
        def read(packet,j):
            return scale*(w[:,:,j,None]*packet.index_select(2,self.grid)).sum(1)
        mid,delta=read(one,0),read(two,1)
        if inspect:
            return pred,observed[:,0],support,kernel,mix,delta
        return _join(mid,delta),loss

    def forward(self,x):
        initial,shift,*_=self.evidence(x)
        prior=_join(initial[:,0]+shift,initial[:,1]).float()
        if self.arm.startswith("Ref"):
            return prior+self.gain*self.net(x)
        z=x.flatten(2).index_select(2,self.ids)
        update,loss=self.transport(z)
        pred=prior+update
        return (pred,loss) if self.training and self.arm!="NoProbe" else pred


def build(arm,mask):
    if arm not in ARMS or not np.array_equal(mask,panel.MASK):
        raise ValueError(arm)
    return Relay(arm)


if __name__=="__main__":
    from . import relay
    train.run(Path(sys.argv[1]),"relay",int(sys.argv[2]),relay)
