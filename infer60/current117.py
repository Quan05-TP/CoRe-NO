"""Time-reversal decomposition of exterior response innovations.

A spatial estimate and an independently trained H53 are available to
every model. Between-window order in the lead adapter enters only
through signed transition moments. No clock or slot index is an input.
"""
import torch
from torch import nn
from . import reader117 as x
from .transfer83 import amp,dot,signed,dense
from .network80 import ctr
from .moment111 import prod,apply,power

ARMS=("Current117","Even117","Permuted117","Attention117","State117","NoPair117")
DIM=24
W=96
K=7
N=20


def transitions():
    # Shape lag x edge, with both endpoints belonging to the same region.
    k=torch.arange(N).unflatten(0,(4,5))
    ids=[]
    mask=[]
    for d in range(1,4):
        for i in range(4):
            for j in range(5-d):
                ids.append([k[i,j],k[i,j+d]])
                mask.append([float(d-1==a and i==b)/(5-d)for a in range(3)for b in range(4)])
    a,b=torch.tensor(ids).T
    return a,b,torch.tensor(mask).T.contiguous()


def unit(x):return x/(.22+amp(x))


def signed_fit(z,u,y,target,a,b,mask,penalty,odd,shrink):
    # Reversal leaves the midpoint of a pair unchanged and negates the
    # secant of a hidden response. Use every within-corner displacement
    # at lags five, ten and fifteen. Use even instruments.
    def left(z):return z.index_select(2,a)
    def right(z):return z.index_select(2,b)
    mid=.5*(left(z)+right(z))
    def moments(v):return (mask@prod(mid,v)).unflatten(2,(3,4))
    R=moments(.5*(left(u)+right(u)))
    S=moments(.5*(right(y)+odd*left(y)))
    S=torch.cat((2.*S[:,:,:1],S[:,:,1:2],(2./3.)*S[:,:,2:]),2)
    A=R.mean(3)
    B=S.mean(3)
    strength=power(A).mean(2,True)
    sy=power(B).mean(2,True)
    cross=prod(A,B).mean(2,True)
    signal=power(R).mean((2,3)).unsqueeze(2)
    noise=(signal-strength).clamp_min(0.)/3.
    # A conditioning diagnostic on the lagged cross-moments. Variation of
    # the first stage penalizes extrapolation when only one corner moves.
    width=(power(cross)/(sy+.003)).clamp_min(0.)
    importance=width/(strength+.003)
    rel=strength/(signal+.003)
    ridge=penalty*(.035+.35*signal)+.5*noise
    den=strength+ridge
    weight=cross/torch.cat((den,den),-1)
    # Linearized influence of each corner on the cross product.
    delta=prod(R-A.unsqueeze(3),B.unsqueeze(3))+prod(A.unsqueeze(3),S-B.unsqueeze(3))
    spread=power(delta.mean(2)).mean(2,True)/3.
    confidence=power(cross)/(power(cross)+spread+.000001)
    margin=confidence*importance
    drop=1.-shrink*(1.-margin)
    estimate=apply(target,weight)*torch.cat((drop,drop),-1)
    return estimate,torch.cat((rel,importance,confidence,strength/den),-1)


class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in ARMS
        self.name=name
        self.register_buffer("paired",torch.tensor(float(name!="NoPair117")))
        self.register_buffer("even",torch.tensor(1. if name=="Even117"else -1.))
        self.register_buffer("attention",torch.tensor(float(name=="Attention117")))
        self.register_buffer("disabled",torch.tensor(float(name=="State117")))
        self.register_buffer("decay",torch.tensor(.74))
        self.register_buffer("invert",torch.tensor(1.))
        a,b,mask=transitions()
        self.register_buffer("a",a)
        self.register_buffer("b",b)
        self.register_buffer("mask",mask)
        self.register_buffer("times",torch.arange(N).unflatten(0,(4,5))[:,[0,3,1,4,2]].flatten()
                   if name=="Permuted117"else torch.arange(N))
        self.register_buffer("view",torch.tensor(x.p.ch.table(14)))
        obs,resp=x.p.orbits()
        self.register_buffer("obs",torch.tensor(obs))
        self.register_buffer("ret",torch.tensor(resp.argsort(1).copy()))
        self.register_buffer("prior",torch.tensor([-.5,-1.,-.6,-.9,-.7,-.7,1.6]))
        self.descriptor=dense(x.p.CTX+3*K+2,W,W)
        self.modulate=nn.Linear(W,DIM*6)
        self.select=dense(2*W+3*K,128,K+DIM+4)
        self.extract=signed(84+16,2*DIM)
        self.measure=signed(203,2*DIM)
        self.latent=signed(16+16,2*DIM)
        self.read=signed(2*DIM,16)
        self.side=signed(84+16,192)
        self.space=signed(192,16)
        self.style=nn.Linear(2*W,192)
        self.gain=dense(2*W+4*DIM+6,128,2*DIM+3)

    def forward(self,z,report=False):
        obs,ctx,base,truth,h,anchor=x.read(z)
        p=torch.cat((base,anchor.unsqueeze(2)),2)
        err=amp(p[:,:N]-truth[:,:,None]).squeeze(-1)
        scale=amp(truth)
        mass=.03+scale.mean(1)
        risk=err.mean(1)/mass
        gap=err.unflatten(1,(4,5)).mean(2).std(1,unbiased=False)/mass
        distance=((ctx[:,:N]-ctx[:,N:])/(.48+ctx[:,:N].std(1,unbiased=False,keepdim=True))).square().mean(-1)
        near=(-distance).softmax(-1)[:,None]
        local=((near@err)/(.03+near@scale)).squeeze(1)
        feat=torch.cat((ctx,amp(p).squeeze(-1),dot(p,p[:,:,-1:]).squeeze(-1),
                       amp(p-p[:,:,-1:]).squeeze(-1),ctx[...,4:6].abs()),-1)
        tokens=self.descriptor(feat)
        global0=torch.cat((tokens[:,:N].mean(1),tokens[:,N]),-1)
        score=self.select(torch.cat((global0,risk,gap,local),-1))
        logits,reg,bias=score.split((K,DIM,4),-1)
        w=(logits+self.prior-14.*(.06+risk).log()).softmax(-1)
        ref=(w[:,None,:,None]*p).sum(2)
        v=self.view[:,81:]-81
        outer=ref[:,:,v].transpose(1,2)
        pack=torch.cat((obs[:,:,self.obs].transpose(1,2),outer),-1)
        m,d,l=h.split((97,97,9),-1)
        def rot(s):return s[:,:,self.view[:,:s.size(-1)]].transpose(1,2)
        series=torch.cat((rot(m),rot(d),rot(l)),-1)
        hidden=torch.cat((rot(m)[...,81:],rot(d)[...,81:]),-1)
        mx,mz,my=(1.+.35*self.modulate(tokens)[:,None].tanh()).chunk(3,-1)
        X=unit(self.extract(pack))*mx
        Z=unit(self.measure(series))*mz[:,:,:N]
        Y=unit(self.latent(hidden))*my[:,:,:N]
        def past(f):return f[:,:,:N].index_select(2,self.times)
        u,v,y=past(X),past(Z),past(Y)
        query=X[:,:,N:]
        lam=.008+.26*reg[:,None,None].sigmoid()
        motion,check=signed_fit(v,u,y,query,self.a,self.b,self.mask,lam,self.even,self.decay)
        # Attention has the same access to measured hidden positions.
        # Its memory is order-free, including in the evidence features.
        coeff=((query@(u+.35*v).transpose(-1,-2))/(2*DIM)**.5).softmax(-1)
        alt=coeff@y
        path=(motion*(1.-self.attention)+alt*self.attention)*self.invert*(1.-self.disabled)
        check=check*(1.-self.attention)*(1.-self.disabled)
        side=self.side(pack[:,:,N:])
        style=self.style(global0)[:,None,None].tanh()
        space=self.space(side*(1.+style))
        bend=self.space(side.tanh()*(1.-style))
        baseline=outer[:,:,N:]
        extra=torch.cat((amp(space),amp(bend),amp(baseline),amp(path),dot(space,baseline),amp(y).mean(2,True)),-1)
        gain,weights=self.gain(torch.cat((global0[:,None,None].expand(-1,8,1,-1),check,extra),-1)).split((2*DIM,3),-1)
        route=self.read(path*(1.+gain.tanh()))
        coef=(weights+bias[:,None,None,:3]).tanh()
        def restore(a):
            a=ctr(a)
            return a.gather(-1,self.ret[None,:,None].expand_as(a)).mean(1).squeeze(1)
        field=baseline*(1.+.55*bias[:,None,None,3:].tanh())+coef[...,:1]*space+coef[...,1:2]*bend
        change=coef[...,2:]*route
        value=restore(field+change)
        if report:
            return value,restore(field),restore(change),check.reshape(len(z),8,4,DIM).mean((1,3)),ref[:,N]
        return value


def make(name):return Model(name)
