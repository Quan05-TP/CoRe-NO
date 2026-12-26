"""Learn signed response updates and their realized one-query value.

The training objective can see the training response and all training
alternatives. At use time the design score is computed before the scalar
is queried. No intervention can read the physical control or source ID.
"""
from typing import NamedTuple
import torch
from torch import nn
import torch.nn.functional as F
from .aperture import Encode,rms


class State(NamedTuple):
    mean:torch.Tensor
    rows:torch.Tensor
    diag:torch.Tensor
    ctx:torch.Tensor
    amp:torch.Tensor
    ref:torch.Tensor
    scale:torch.Tensor


class Unit(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.fn=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w*2),nn.SiLU(),nn.Linear(w*2,w))
    def forward(self,x):
        return x+self.fn(x)


def solve(m,b):
    # Adding independent observation noise makes the block positive definite.
    h,_=torch.linalg.cholesky_ex(m)
    return torch.cholesky_solve(b,h)


def posterior(prior,ids,raw):
    # Parallel evaluation for arbitrary subsets. Padded coordinates get zero
    # loading, their own unit diagonal and no innovation.
    mean,u,d=prior[:3]
    if ids is None:return mean,u
    a=torch.arange(len(u),device=ids.device)[:,None]
    mask=(ids>=0)
    pos=ids.clamp_min(0)
    z=(raw-prior.ref[a,pos])/prior.scale[a,pos]
    v=u[a,pos]*mask.unsqueeze(2)
    cond=(v@v.transpose(-1,-2))+torch.diag_embed(d[a,pos])
    e=(z-mean[a,pos])*mask
    h=solve(cond,torch.cat([e.unsqueeze(-1),v],2))
    t=u@v.transpose(-1,-2)
    shift=t@h
    return mean+shift[...,0],u-shift[...,1:]


def marginal(prior,ids,raw):
    mean,w=posterior(prior,ids,raw)
    q=prior.rows
    var=((w[:,:288]*q[:,:288]).sum(-1)+prior.diag).clamp_min(.001)
    cross=w[:,:288]@q[:,288:].transpose(-1,-2)
    beta=cross/var[:,:,None]
    amount=(beta*cross).mean(-1)
    return mean,var,beta,amount


class Effect(nn.Module):
    def __init__(self,width=192,rank=12,n=2,kind="Effect"):
        super().__init__()
        self.kind=kind
        self.enc=Encode()
        self.rank=rank
        self.width=width
        self.level=nn.Linear(self.enc.signed,3*width,bias=False)
        self.input=nn.Linear(self.enc.even,width)
        self.shared=nn.Sequential(*(Unit(width)for _ in range(n)),nn.LayerNorm(width))
        self.drive=nn.Linear(width,width)
        self.direct=nn.Linear(width,304,bias=False)
        self.factor=nn.Linear(width,304*rank)
        self.diag=nn.Linear(width,288)
        self.value=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,288))
        # Retain the pilot checkpoint schema. Reliability was never fit here.
        self.errors=nn.Sequential(nn.Linear(width,96),nn.SiLU(),nn.Linear(96,3)).requires_grad_(False)
        self.register_buffer("shrink",torch.cat([torch.ones(288),torch.full((16,),.5)]))
        self.register_buffer("scale",torch.tensor(rank**-.5))

    def forward(self,x):
        s,t,a,r,den=self.enc(x)
        z,f,g=self.level(s).chunk(3,-1)
        h=self.shared(self.input(t)+1.8*(f.tanh()*g.tanh()))
        m=self.direct(z*(self.drive(h)+.43))*self.shrink
        rows=self.factor(h).unflatten(-1,(304,self.rank))*self.scale
        diag=.03+F.softplus(self.diag(h)-1.)
        return State(m,rows,diag,h,a,r,den)

    def reward(self,q,mean,var,beta,amount):
        # The extra term depends on prefix contrasts. The covariance score
        # remains conditional on the entire design. Fit both to realized
        # improvement, which may be negative for an inaccurate update.
        correction=self.value(q.ctx.detach())
        return amount.detach()+.04*correction

    def reliability(self,q,mean,var,beta,amount):
        raise NotImplementedError('No calibrated confidence in this control')

    def loss(self,all_x,ids):
        x,y=all_x[:,:67],all_x[:,355:]
        q=self(x)
        t=(all_x[:,67:355]-q.ref)/q.scale
        obs=all_x[:,67:355].gather(1,ids.clamp_min(0))
        mean,var,beta,amount=marginal(q,ids,obs)
        target=y/q.amp
        dx=t-mean[:,:288]
        err=mean[:,288:]-target
        post=err[:,None]+beta*dx.unsqueeze(-1)
        before=(err.square().mean(-1,keepdim=True)+.003**2).sqrt()
        after=(post.square().mean(-1)+.003**2).sqrt()
        # Smooth per-window RMS stabilizes the contribution of extreme pulses.
        norm=(.3+target.square().mean(1,keepdim=True)).sqrt()
        scale=(.65+.35*norm).detach()
        forecast=((before+.80*after.mean(1,keepdim=True))/scale).mean()
        measure=(F.smooth_l1_loss(mean[:,:288],t,reduction="none")/(1.+t.abs())).mean()
        # Soft emphasis on queries likely to be used. No gradient through
        # choice weights or the realized utility labels.
        value=self.reward(q,mean,var,beta,amount)
        mask=torch.zeros_like(value).scatter_add_(1,ids.clamp_min(0),(ids>=0).to(value))
        p=(amount.detach().clamp_max(1.)*25.-mask*100.).softmax(1)
        queried=((p*after).sum(1,keepdim=True)/scale).mean()
        gain=((before-after)/scale).detach().clamp(-.6,.6)
        value_loss=F.smooth_l1_loss(value,gain,beta=.035,reduction='none')
        gain_loss=(.5*value_loss.mean()+.5*(value_loss*p).sum(1).mean())
        nll=(var.log()+dx.detach().square().clamp_max(9.)/var).mean()
        return forecast+.35*queried+.2*measure+.012*nll+1.7*gain_loss
