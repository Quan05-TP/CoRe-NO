"""Signed temporal transfer, observable exterior validation and recovery scores."""
import torch
from torch import nn
import numpy as np
from evolve import net
from . import menu,laws

ARMS=("Transfer","Blind","Static","Direct","Plain","Pool","FNO","UNet","ConvGRU","Set","DeepONet")
BASELINES=ARMS[3:]


def criterion(p,y):
    def rms(a):
        return (a.square().mean(-1)+1.e-10).sqrt()
    return (rms(p-y)/(.03+rms(y))).mean()


def mlp(n,w,d):
    return nn.Sequential(nn.Linear(n,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,d))


def geometry():
    u=menu.PLANS
    dims=np.column_stack(np.unravel_index(np.arange(400),(20,20)))
    xy=u[:,:,2:]
    d=dims[None,:,None]-xy[:,None]
    lift=np.exp(-(d*d).sum(-1)/5.).reshape(len(u),400,75)
    # Encode each time/channel and its support independently on the grid.
    lift/=np.maximum(lift.sum(-1,keepdims=True),1.e-6)
    meta=np.concatenate([xy/9.5-1,(u[:,:,:1]-8)/8,np.eye(3)[u[:,:,1]]],-1)
    return torch.tensor(lift,dtype=torch.float32),torch.tensor(meta,dtype=torch.float32)


class Reader(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        self.register_buffer("rot",torch.tensor(laws.ROT,dtype=torch.float32))
        lift,meta=geometry()
        self.register_buffer("meta",meta,persistent=False)
        if arm in ("Transfer","Blind","Static"):
            self.mixer=mlp(7+20+13+13+6,48,16)
        elif arm in ("FNO","UNet","ConvGRU"):
            self.register_buffer("lift",lift,persistent=False)
            # Learn a five-channel representation of typed, time-stamped samples.
            self.embed=mlp(7,20,5)
            self.body={"FNO":net._FNO,"UNet":net._UNet,"ConvGRU":net._ConvGRU}[arm]()
            self.gain=nn.Parameter(torch.zeros(()))
            support=torch.tensor(np.stack([np.tile(np.linspace(-1,1,20),(20,1)),
                                           np.tile(np.linspace(-1,1,20),(20,1)).T]),dtype=torch.float32)
            self.register_buffer("grid",support,persistent=False)
        elif arm=="DeepONet":
            self.branch=mlp(75+25*6,96,48)
            self.trunk=mlp(2,48,48)
            self.register_buffer("sites",torch.tensor((menu.CENTER-9.5)/2,dtype=torch.float32))
        elif arm=="Set":
            self.encoder=mlp(7,48,48)
            self.decoder=mlp(96,64,16)
        elif arm=="Pool":
            self.router=mlp(14,40,8)
        else:
            self.router=mlp(14+7+6,48,9)
            if arm=="Transport":
                self.propagator=mlp(6,40,16)

    def transfer(self,z,ids,feat):
        # Use odd symmetry: reversing all deviations reverses the predicted
        # response. Only even descriptors enter the signed coefficient map.
        old=feat[:,:,:7]
        new=feat[:,:,14:20]
        desc=feat[:,:,20:40]
        if self.arm=="Static":
            new=torch.zeros_like(new)
        if self.arm!="Transfer":
            desc=torch.zeros_like(desc)
        proposal=torch.cat((old,new),2)
        # Normalize within each frequency without reference to other cases.
        scale=proposal.square().mean(2,keepdim=True).add(1.e-7).sqrt()
        lin=proposal/scale
        pilot=z[:,:50].reshape(-1,5,10)
        extra=z[:,50:].reshape(-1,5,5)
        def motion(x):
            return x.diff(dim=1).square().mean((1,2)).add(1.e-7).sqrt()
        meta=self.meta.index_select(0,ids)[:,50:]
        obs=torch.stack((motion(pilot),motion(extra),meta[:,0,2],
                         *meta[:,:,3:].mean(1).unbind(1)),1)
        features=torch.cat((feat[:,:,7:14],desc,lin.abs(),
                            lin*lin.mean(2,keepdim=True),obs[:,None].expand(-1,16,-1)),2)
        out=self.mixer(features.asinh())
        # Nonnegative support over candidate characteristics and abstention,
        # plus a bounded signed correction shared across the selected modes.
        w=out[:,:,:14].softmax(2)[:,:,:13]
        a=(proposal*w).sum(2)*(1.+out[:,:,14].tanh())
        return a,out[:,:,15]

    def forward(self,z,ids,feat):
        if self.arm in ARMS[:3]:
            return self.transfer(z,ids,feat)[0]@self.rot.T
        feat=feat[:,:,:14]
        meta=self.meta.index_select(0,ids)
        signal=z.unsqueeze(-1)
        obs=torch.cat([signal,meta],2)
        basis=feat[:,:,:7]
        prior=basis[:,:,0]@self.rot.T
        if self.arm in ("FNO","UNet","ConvGRU"):
            lift=self.lift.index_select(0,ids)
            a=(lift@self.embed(obs)).transpose(1,2).reshape(-1,5,20,20)
            grid=self.grid[None].expand(len(z),-1,-1,-1)
            static=torch.cat([grid,lift.amax(2).view(-1,1,20,20)],1)
            y=self.body(a,static)
            return prior+self.gain*(y[:,1,8:12,8:12]-y[:,0,8:12,8:12]).flatten(1)
        if self.arm=="Set":
            f=self.encoder(obs)
            return prior+self.decoder(torch.cat((f.mean(1),f.amax(1)),1))
        if self.arm=="DeepONet":
            x=self.branch(torch.cat((z,meta[:,50:].flatten(1)),1))
            return prior+x@self.trunk(self.sites).T
        if self.arm=="Pool":
            weights=self.router(feat.asinh()).softmax(2)
            return (weights[:,:,:7]*basis).sum(2)@self.rot.T
        # The regressor receives a bounded estimate of joint variation and
        # each action relative to the across-law local magnitude.
        rms=(basis.square().mean(2,keepdim=True)+1.e-6).sqrt()
        def activity(x):
            return x.diff(dim=1).square().mean((1,2)).add(1.e-6).sqrt()
        pilot=z[:,:50].reshape(-1,5,10)
        follow=z[:,50:].reshape(-1,5,5)
        desc=torch.stack((activity(pilot),activity(follow),meta[:,50,2],
                          *meta[:,50:,3:].mean(1).unbind(1)),1)[:,None].expand(-1,16,-1)
        a=torch.cat((feat.asinh(),basis/rms,desc),2)
        if self.arm=="Global":
            a=a.mean(1,keepdim=True).expand(-1,16,-1)
        out=self.router(a)
        if self.arm=="Transport":
            extra=(self.propagator(meta)*signal).sum(1)/75.
        else:
            extra=basis[:,:,0]
        actions=torch.cat([basis,extra[:,:,None]],2)
        if self.arm=="Plain":
            return out[:,:,0]@self.rot.T
        # Last action abstains. Do not supervise the reliability estimates
        # with gradients from the final prediction.
        w=out.softmax(2)
        return (w[:,:,:8]*actions).sum(2)@self.rot.T

    def loss(self,z,ids,feat,y):
        if self.arm not in ARMS[:3]:
            return criterion(self(z,ids,feat),y)
        a,logit=self.transfer(z,ids,feat)
        truth=y@self.rot
        helpful=((2*truth-a)*a>0).float().detach()
        ce=nn.functional.binary_cross_entropy_with_logits(logit,helpful)
        # Optimize candidate quality before applying the abstention rule.
        return criterion(a@self.rot.T,y)+.08*ce
