"""Learn the conditional slopes of unsquared RMS, with a fixed anchor.

For a fixed direction the loss is convex. Secants of the gain along
successive grid cells are bounded by one and decreasing after dividing
by the direction norm. Predict a conditional mean of these scalar secants.
This is a working transfer model, not a certified error envelope.
"""
import torch,numpy as np
from torch import nn
from . import lens142 as m
from .design80 import ctr

GRID=(0.,.1,.25,.45,.7,1.,1.25)
D=len(GRID)-1
K=len(m.LABELS)+1
BATCH=256
WIDTH=64
NAMES=("Curve","Short","Strict","Free","NoReader","NoKernel","OnlyReader","Light","Hard","Uniform","H53","Reader")
EPS=1.e-16


def norm(v):return v.square().mean(-1).clamp_min(1.e-30).sqrt()


def angle(a,b):return (a*b).mean(-1)/(norm(a)*norm(b)).clamp_min(1.e-15)


def pack(fields,info,context,scale,drift,reader):
    # Inputs are outputs of the fixed H142 subsystem plus *one* neural
    # reader. The network cannot look at alternative reader predictions.
    p=reader.double()/scale[...,None]
    v=torch.cat((fields,p[:,:,None]),2)
    delta=v-v[:,:,:1]
    baseline=v[:,:,0]
    local=info.new_zeros((*p.shape[:2],1,info.size(-1)))
    side=torch.cat((info,local),2)
    d,ref=delta[:,:,-1],v[:,:,0]
    side[:,:,-1,17:]=torch.stack((m.lognorm(norm(p)),m.lognorm(norm(d)),angle(p,ref),
                angle(p,v[:,:,m.LABELS.index("KWiener")]),angle(drift,d),m.dot(drift,d)),-1)
    idx=torch.eye(K,device=v.device,dtype=side.dtype)[None,None].expand(*v.shape[:2],-1,-1)
    extra=torch.stack((angle(delta,d[:,:,None]),angle(delta,ref[:,:,None]),angle(v,p[:,:,None]),
                       m.lognorm(norm(v-p[:,:,None])),angle(delta,v),
                       m.ratio(norm(v),norm(ref[:,:,None]))),-1)
    features=torch.cat((side,extra,idx),-1)
    expected=23+6+K
    assert features.shape==(*reader.shape[:2],K,expected)
    return tuple(z.flatten(0,1).float().contiguous()for z in (
        features.clamp(-6.,6.),context,baseline,delta))


def truth(base,delta,y):
    # The derivative on each *finite interval* includes nondifferentiable
    # events and is numerically stable under zero and small changes.
    grid=delta.new_tensor(GRID)
    u=(y-base)[:,None,None]
    r=u-grid[None,None,:,None]*delta[:,:,None]
    a=norm(r)
    length=norm(delta)
    # Rationalized difference of distances avoids cancellation for small d.
    slope=((r[:,:,1:]+r[:,:,:-1])*delta[:,:,None]).mean(-1)
    slope=slope/((a[:,:,1:]+a[:,:,:-1])*length[...,None]).clamp_min(1.e-20)
    return slope.clamp(-1.,1.),length


def dense(n,k):
    return nn.Sequential(nn.Linear(n,WIDTH),nn.SiLU(),nn.Linear(WIDTH,k))


class Model(nn.Module):
    def __init__(self,family="Curve"):
        super().__init__()
        self.family=family
        self.rec=dense(23+6+K,WIDTH)
        self.law=dense(36,WIDTH)
        self.head=dense(WIDTH*3,2*D+1)
        self.register_buffer("width",torch.tensor(GRID).diff())
        self.register_buffer("grid",torch.tensor(GRID[1:]))
        self.register_buffer("mask",torch.tensor([0.]+[1.]*(K-1)))
        self.register_buffer("source",torch.tensor([0.]*(K-1)+[1.]))
        self.register_buffer("simple",torch.tensor([0.,1.,1.,1.,1.,1.]+[0.]*(K-7)+[1.]))
        assert len(self.simple)==K

    def read(self,x,c):
        r=self.rec(x)
        z=self.law(c)
        h=torch.cat((r,z[:,None].expand_as(r),r.mean(1,True).expand_as(r)),2)
        a,b=self.head(h).split((D+1,D),2)
        # Survival curve on D adjacent intervals. Reparameterize by a
        # probability distribution on D+1 stopping knots. Initialize at
        # a gently decreasing curve near zero.
        bias=a.new_zeros(D+1)
        bias[0]=1.7
        bias[-1]=1.0
        pred=1.-2.*(a+bias).softmax(-1).cumsum(-1)[...,:D]
        return pred,b.sigmoid()

    def route(self,base,delta,slope,cost,penalty=.14,temp=.20,mask=None,limit=D):
        # Penalized cumulative gain. A zero direction and knot 0 are
        # represented by a common explicit abstention rather than K ties.
        length=norm(delta)
        gain=((slope-penalty*cost)*self.width).cumsum(-1)[...,:limit]
        allowed=(self.mask if mask is None else mask)[None,:,None]
        length=length.clamp_max(12.)
        score=gain*length[...,None]
        top,best=score.max(-1)
        weight=top.clamp_min(0.)*allowed[...,0]
        # Retain only rays with positive integrated support. Lower
        # temperature concentrates weight near the best predicted ray.
        scale=weight.amax(1,True)
        w=(weight/(scale+1.e-12)).pow(1./temp)
        w=w/w.sum(1,True).clamp_min(1.e-12)
        action=self.grid[best]
        mixture=w*action
        pred=base+torch.sum(delta*mixture[...,None],1)
        margin=(w*top).sum(1)
        return pred,margin,mixture

    def forward(self,x,c,base,delta):
        a,b=self.read(x,c)
        return self.route(base,delta,a,b)[0]

    def loss(self,raw,target,weight):
        x,c,base,delta=raw
        p,w=self.read(x,c)
        y,l=truth(base,delta,target)
        e=(p-y).square()
        # Regression teaches signed preference, the second head learns
        # absolute slope error. It is never treated as a confidence interval.
        q=(w-(p.detach()-y).abs().clamp_max(1.)).square()
        wt=(l/(.1+l))*self.mask[None]
        main=((e+.18*q)*wt[...,None]).mean((1,2))
        # A separate smooth action loss rewards actual RMS of the mixture.
        gm=(p*self.width).cumsum(-1)
        rates=(12.*gm).softmax(-1)
        action=(rates*self.grid).sum(-1)
        utility=(rates*gm).sum(-1)
        z=utility*torch.sqrt(l.clamp_min(1.e-9))
        mix=(22.*z).softmax(1)*action
        pred=base+(delta*mix[...,None]).sum(1)
        error=((pred-target).square().mean(-1)+1.e-10).sqrt()
        if self.family=="Direct":return (error*weight).mean()+.02*main.mean()
        if self.family=="Squared":
            return (weight*(pred-target).square().mean(-1)).mean()+.02*main.mean()
        return (main + .055*error*weight).mean()

    def variants(self,x,c,base,delta):
        p,w=self.read(x,c)
        moves=[{},dict(limit=3),dict(penalty=.32),dict(penalty=0.),
          dict(mask=self.mask-self.source),dict(mask=self.simple),dict(mask=self.source),
          dict(penalty=.06),dict(temp=.022),dict(temp=1.)]
        outputs=[self.route(base,delta,p,w,**r)for r in moves]
        vals=torch.stack([r[0]for r in outputs]+[base,base+delta[:,-1]],1)
        pred,margin,a=outputs[0]
        info=torch.stack((margin,norm(pred-base),a.sum(1),a[:,-1],(a>0.).sum(1),
                          norm(base),norm(delta[:,-1])),1)
        assert vals.shape[1]==len(NAMES)
        return vals,info
