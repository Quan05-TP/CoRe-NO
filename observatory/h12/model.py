"""Conditional gain regression in an orthonormal basis of center changes."""
import torch
from torch import nn
from observatory.h11 import model as previous
from . import moments

ARMS=("gain","direct","single","bank","H11","H10","FNO","ConvGRU","UNet","Pool")
NEURAL=ARMS[4:]
def mlp(n,out,w=40):
    return nn.Sequential(nn.Linear(n,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,out))

def score_target(a,y):
    """Realized reduction in squared error from zero change."""
    return a*(2*y[...,None]-a)

class Reader(nn.Module):
    def __init__(self,arm,layouts):
        super().__init__()
        self.arm=arm
        self.register_buffer("basis",torch.tensor(moments.BASIS,dtype=torch.float32))
        self.register_buffer("idx",torch.tensor(moments.CENTER,dtype=torch.long))
        self.register_buffer("place",torch.eye(100)[self.idx])
        if arm in ("H10","H11","FNO","UNet","ConvGRU"):
            self.net=previous.Reader("full" if arm=="H11" else arm,layouts)
        elif arm=="Pool":
            self.net=mlp(16,8)
        else:
            self.net=mlp(25,16)
            if arm!="bank":
                g=torch.as_tensor(layouts.copy(),dtype=torch.float32)-9.5
                u=torch.arange(8.,12.)-9.5
                delta=torch.cartesian_prod(u,u)[None,:,None]-g[:,None]
                r=delta.square().sum(-1,keepdim=True).sqrt()
                phi=torch.cat((delta/6.,r/6.,delta/(r+.1),torch.exp(-delta.square()/2)),dim=3)
                self.register_buffer("geometry",phi)
                self.kernel=mlp(7,6,24)

    def modes(self,y):
        return (y[:,1]-y[:,0]).index_select(1,self.idx)@self.basis

    def patch(self,prior,mode):
        update=(mode-self.modes(prior))@self.basis.T@self.place
        return prior+torch.stack((-.5*update,.5*update),1)

    def decide(self,z,ids,feat):
        eps=1.e-4
        cand=feat[:,:,:7]
        aux=feat[:,:,7:]
        scale=aux[:,:,-1:].clamp_min(.005)
        activity=z.diff(dim=1).square().mean((1,2)).add(1.e-6).sqrt()
        if self.arm=="bank":
            extra=torch.zeros_like(cand[:,:,0])
        else:
            # Learned transport of level, increments and signed local flux.
            v=z.diff(dim=1)
            signal=torch.cat((v,z[:,-1:],v[:,-1:]*z[:,-1:]),dim=1)
            kernel=self.kernel(self.geometry.index_select(0,ids))
            proposal=(kernel*signal.transpose(1,2)[:,None]).sum((2,3))/4.
            extra=.45*activity[:,None]*(proposal@self.basis/(activity[:,None]+.05)).tanh()
        a=torch.cat((cand,extra[...,None]),-1)
        std=a/scale
        features=torch.cat((aux,std.asinh(),std.abs().asinh()),-1)
        if self.arm=="single":
            features=features.mean(1,keepdim=True).expand(-1,16,-1)
        raw=self.net(features)
        # One conditional regression for the signed cross term per action.
        # The second half estimates the chance of improving on zero change.
        loc,logit=raw.chunk(2,-1)
        cross=4.*loc.tanh()*std
        gains=2*cross-std.square()
        signed=logit.sigmoid()
        # Reliability contributes a bounded offset to the choice logits.
        if self.arm=="direct":
            logits=loc
        else:
            logits=(gains.clamp(-4.,4.)*4.+2*(signed-.5))
        # Abstention competes with every direction, independently per coefficient.
        logits=logits+torch.log(std.abs()+.008)
        action=torch.cat((logits,torch.full_like(logits[:,:,:1],-1.)),2).softmax(2)
        mix=action[:,:,:-1]
        prediction=(mix*a).sum(-1)
        return prediction,dict(gain=gains,sign=logit,candidates=a,scale=scale,
                                confidence=1-action[:,:,-1],mix=mix)

    def forward(self,z,ids,prior,feat):
        if self.arm in NEURAL:
            if self.arm=="Pool":
                w=self.net(feat.asinh()).softmax(-1)
                return self.patch(prior,(w[:,:,:7]*feat[:,:,:7]).sum(2)),None
            return self.net(z,ids,prior),None
        pred,info=self.decide(z,ids,feat)
        return self.patch(prior,pred),info

    def loss(self,z,ids,prior,feat,y):
        p,d=self(z,ids,prior,feat)
        loss=criterion(p,y)
        if d is not None and self.arm!="direct":
            # Targets are measured outcomes for each proposed action, not
            # gradients of the training labels through the proposal.
            a=d["candidates"].detach()
            scale=d["scale"]
            g=score_target(a,self.modes(y))/scale.square()
            weight=(a.abs()/scale).clamp(.015,1.)
            gap=torch.nn.functional.smooth_l1_loss(d["gain"],g.clamp(-8.,8.),reduction="none")
            sign=torch.nn.functional.binary_cross_entropy_with_logits(d["sign"],(g>0).float(),reduction="none")
            loss=loss+.06*(gap+.3*weight*sign).mean()
        return loss

def criterion(p,y):
    from pathway.train import objective
    from pathway.train import center
    d=center((p[:,1]-p[:,0])-(y[:,1]-y[:,0]))
    t=center(y[:,1]-y[:,0])
    def norm(x):
        return x.flatten(1).square().mean(1).add(1.e-7).sqrt()
    return .8*(norm(d)/(norm(t)+.03)).mean()+.2*objective(p,y)
