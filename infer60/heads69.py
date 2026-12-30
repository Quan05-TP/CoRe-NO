"""Source supervision of conditional transport in two spatial bands.

The reader has a hard information boundary. It only sees its purchased
packet, measured exterior support, and a frozen common H53 estimate.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from . import secant69 as s
from .episodes69 import energy,meanfree

# Distinct heads receive the *same* tensor. Some explicitly remove channels.
HEADS=("Transport","NoPhase","NoFolds","NoHistory","Gate","Uncapped",
       "ResidualMLP","RidgeStack","OneBand","NoSkill")
# 12 packet codes, 10 packet invariants, 31 support statistics.
# 8 initial signed responses, with mean removed, times two spatial bands.
D=53
P=8
S=2
M=S*P
NORM=1.e-6
SIZE=D+2*M+S*P*P+16*M
SEED=6900701


def planar(device,dtype):
    u=torch.arange(4,device=device,dtype=dtype)
    x=((u+.5)*math.pi/4.).cos()
    a=torch.stack((x[None].expand(4,-1),x[:,None].expand(-1,4))).reshape(2,-1)
    return a.T@a/8.


def package(z,anchor,u,info,hist,moves):
    """All quantities in the reference frame of a measured motion scale u."""
    b=z.shape[0]
    assert z.shape==(b,77)and moves.shape==(b,7,16)
    # H53 also has an intermediate gap (8), omitted from both H69 books.
    raw=z[:,75:76]
    packed=torch.where(raw>=12,raw-6,raw)
    code=(packed==torch.arange(12,device=z.device)).to(z)
    a=meanfree(anchor)/u
    moves=torch.cat((a[:,None],moves),1)
    low=moves@planar(z.device,z.dtype)
    bands=torch.stack((low,moves-low),1)
    rms=energy(bands).clamp_min(NORM)
    unit=bands/rms
    cov=s.dot(unit,unit)/16.
    # Keep very small motions visible while bounding their leverage.
    gain=rms.squeeze(-1)
    ref=gain[...,:1]
    ratio=(gain.log()-ref.log()).clamp(-10.,10.)
    row=torch.cat((code,info,hist,gain.log().clamp(-12.,6.).flatten(1),
                   ratio.flatten(1),cov.flatten(1),bands.flatten(1)),-1)
    assert row.shape==(b,SIZE)
    return row


class Readout(nn.Module):
    def __init__(self,method):
        super().__init__()
        self.method=method
        assert method in HEADS
        keep=torch.ones(D)
        vec=torch.ones(P)
        if method=="NoPhase":
            vec[2:4]=0.
            keep[22+22:22+26]=0.
        if method=="NoFolds":
            vec[4:6]=0.
            keep[22+11:22+19]=0.
            keep[22+27:22+29]=0.
            keep[-1]=0.
        if method=="NoHistory":
            vec[1:]=0.
            keep[22:]=0.
        if method=="RidgeStack":
            vec[2:6]=0.
            keep[22+11:22+19]=0.
            keep[22+22:22+26]=0.
            keep[22+27:22+29]=0.
            keep[-1]=0.
        mask=torch.cat((keep,vec.repeat(2*S),(vec[:,None]*vec[None,:]).flatten().repeat(S)))
        self.register_buffer("mask",mask,persistent=False)
        self.register_buffer("active",vec[None,None,:,None],persistent=False)
        first=SIZE-16*M
        self.hidden=nn.Sequential(nn.Linear(first,192),nn.SiLU(),nn.Linear(192,128),nn.SiLU())
        self.mix=nn.Linear(128,M+S+4)
        if method=="ResidualMLP":
            self.direct=nn.Sequential(nn.Linear(M*16,192,bias=False),nn.Tanh(),
                                      nn.Linear(192,128,bias=False))
            self.residual=nn.Linear(128,16,bias=False)

    def forward(self,features):
        b=features.shape[0]
        obs=self.hidden((features[:,:-16*M]*self.mask).clamp(-12.,12.))
        scores=self.mix(obs)
        proposal=features[:,-16*M:].reshape(b,S,P,16)*self.active
        base=proposal[:,:,0]
        evidence=scores[:,-4:]
        if self.method=="ResidualMLP":
            d=self.direct(proposal.flatten(1).asinh())
            out=base.sum(1)+meanfree(self.residual((1.+obs.tanh())*d))
            return out,evidence
        m=scores[:,:M].reshape(b,S,P,1)
        trust=scores[:,M:M+S,None]
        if self.method=="OneBand":
            m=m.mean(1,True)
            trust=trust.mean(1,True)
        if self.method=="Gate":m=torch.cat((m[:,:,:1],m[:,:,1:]*0.),2)
        # Include zero displacement. Movement can reverse a signed proposal.
        if self.method=="RidgeStack":
            out=(m.softmax(2)*proposal).sum(2)
        else:
            d=(m.tanh()*proposal).sum(2)
            if self.method!="Uncapped":
                radius=energy(base).detach()*.95+.055
                d=d*torch.minimum(radius/energy(d),torch.ones_like(radius))
            out=base+torch.sigmoid(trust)*d
        return meanfree(out.sum(1)),evidence


def risk(x):
    return (x.square().mean(-1)+1.e-8).sqrt()


def objective(net,row,weight=.36):
    pred,info=net(row[:,:SIZE])
    target,anchor=row[:,SIZE:SIZE+16],row[:,SIZE+16:SIZE+32]
    shift=row[:,-1:]
    d=risk(pred-target)
    full=risk(pred-target+shift)
    scale=torch.maximum(energy(target).squeeze(-1)/12.,torch.ones_like(d))
    obj=(.8*d+.2*full)/scale
    if net.method=="NoSkill":return obj.mean()
    # Relative gains and win events against two different decisions.
    # Targets are frozen functions of the realized source losses.
    with torch.no_grad():
        ref=torch.stack((risk(target),risk(anchor-target)),1)
        gain=(ref-d[:,None])/(ref+d[:,None]+1.e-4)
        win=(d[:,None]<ref).float()
    cls=F.binary_cross_entropy_with_logits(info[:,:2],win)
    reg=(info[:,2:].tanh()-gain).square().mean()
    return obj.mean()+.008*(cls+reg)
