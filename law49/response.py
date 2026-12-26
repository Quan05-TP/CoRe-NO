"""Estimate a signed response by solving a conditional flow along a ray.

For the derivative of spatial RMS risk, the ordinate at a trial
action is the conditional mean of a unit residual, not the mean field.
Predict this field along the candidate ray using a monotone spline.
"""
import sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from continuum25.numerical import dct
from interval46 import baseline as B,transport as T
from orbit48 import response as H
from . import runner as U
BASE="40e37fd5d1dbd84ef47ee1bdd530530ea0fcddc81fb3f762bc542704f5b9386b"
PRIMARY="OrbitFlow"
REFIT=("Plain","NoSign")
NAMES=(PRIMARY,"NoBank","NoCurve","NoCost","SingleGain","NoEvidence","OpenFlow","NoRay")
REPLAYS=("Unblocked","ConservativeRay","NoLearned","LearnedOnly","DirectRay")
KNOTS=(0.,.125,.25,.50,.75,1.,1.25,1.5,2.)


def solution(z,t):
    # Recover the first zero of the linearly interpolated slope
    # restricted to [0,2]. Plateaus are resolved to the left.
    delta=(z[...,1:]-z[...,:-1]).clamp_min(1.e-7)
    length=(-z[...,:-1]/delta).clamp(0.,1.)
    return (length*torch.diff(t)).sum(-1)


class Conditional(B.Objective):
    def __init__(self,p,k):
        super().__init__()
        assert p=="Cross"and k in NAMES
        self.kind=k
        self.mode="Main"
        self.laws=T.Library(p)
        self.group=H.Reader(p,"GroupDeep")
        self.register_buffer("basis",dct())
        self.register_buffer("knots",torch.tensor(KNOTS))
        self.register_buffer("grad_idx",torch.tensor([1,4]))
        self.register_buffer("high_idx",torch.tensor([2,3,5,6,7,8,9,10,11,12,13,14,15]))
        # Three equivariant outputs from one branch and one trunk.
        self.group.body=B.block(168,256,3*3*64)
        self.witness=B.block(35+15*3+25*3+18,192,144)
        self.head=B.block(144,192,3*16*6)
        self.slope=B.block(144+3*6,128,3*(len(KNOTS)+3))

    def paths(self,b):
        v,bits=self.group.pack(b)
        raw=self.group.body(torch.cat([torch.cat([v,bits],2),torch.cat([-v,bits],2)]))
        u,w=raw.chunk(2)
        z=.5*(u-w).reshape(len(v),8,3,3,64)
        a=z@self.group.trunk(self.group.center).T*.125
        rays=self.group.average(a).transpose(1,2)
        scatter=a.square().mean((1,4)).transpose(1,2)-rays.square().mean(-1)
        return rays,scatter.clamp_min(0.)

    def dispatch(self,x):
        b,s=B.normalize(x)
        _,_,post,_,safe,evidence,_,strength,_=self.laws.evaluate(b)
        if self.kind=="NoBank":post,safe,evidence,strength=post*0.,safe*0.,evidence*0.,strength*0.
        if self.kind=="NoEvidence":evidence,strength=evidence*0.,strength*0.
        rays,scatter=self.paths(b)
        bank=torch.cat([post[:,:,None],safe[:,:,None],rays],2)
        v=bank@self.basis
        # Amount and direction of activity at distinct physical scales.
        groups=(v[:,:,:,:1],v.index_select(-1,self.grad_idx),v.index_select(-1,self.high_idx))
        grams=torch.stack([(a@a.transpose(-2,-1))/16. for a in groups],2)
        upper=torch.cat([grams[:,:,j].diagonal(dim1=2,dim2=3) for j in range(3)],2)
        full=grams.sum(2)
        changes=b[:,3:]
        other=torch.cat([strength,scatter.flatten(1),
                         changes.mean(2).square(),(changes[:,0]*changes[:,1]).mean(1,True),
                         b[:,:3].mean(2).square()],1)
        f=self.witness(torch.cat([evidence,upper.flatten(1).asinh(),full.flatten(1).asinh(),other],1))
        logits=self.head(f).reshape(len(b),3,16,6)
        if self.kind=="SingleGain":logits=logits.mean(2,True).expand_as(logits)
        weights=logits.softmax(-1)[:,:,:,:5]
        t=v.transpose(2,3)*weights
        prior=t[:,:,:,:2].sum(-1)@self.basis.T
        field=t[:,:,:,2:].sum(-1)@self.basis.T
        base=prior+field
        size=base.square().mean(-1)
        dot=(post*base).mean(-1)
        stats=torch.stack([size,dot,prior.square().mean(2),field.square().mean(2),
                           (prior*field).mean(2),weights.max(-1).values.mean(-1)],2)
        out=self.slope(torch.cat([f,stats.flatten(1).asinh()],1)).reshape(len(x),3,len(KNOTS)+3)
        level=out[:,:,:1]
        rise=F.softplus(out[:,:,1:len(KNOTS)]-1.6)*torch.diff(self.knots)
        curve=torch.cat([level,level+rise.cumsum(2)],2).tanh()
        # Keep the raw action trained even when the estimated best gain
        # is zero. OpenFlow detaches the root from the main RMS term.
        gain=solution(curve,self.knots)
        odds,merit,risk=out[:,:,len(KNOTS):].unbind(2)
        penalty=F.softplus(risk)
        if self.kind=="NoCurve":gain=torch.ones_like(gain)
        if self.kind=="NoRay":gain=2.*merit.sigmoid()
        if self.mode=="Unblocked":gain=torch.ones_like(gain)
        if self.mode=="ConservativeRay":gain=gain*(merit>.25*penalty)
        if self.mode=="NoLearned":base=prior
        if self.mode=="LearnedOnly":base=field
        if self.mode=="DirectRay":base=rays[:,:,0]
        return base*gain[:,:,None],s,base,curve,odds,merit,penalty,gain,rays

    def estimate(self,x):return self.dispatch(x)[:2]

    def loss(self,v,_):
        a,s,base,curve,odds,merit,risk,gain,rays=self.dispatch(v[:,:75])
        y=v[:,75:].reshape(-1,3,16)/s
        def norm(x):return (x.square().mean(-1)+1.e-5).sqrt()
        e,h=norm(a-y),norm(y)
        u=base.detach()
        err=u[:,:,None]*self.knots[None,None,:,None]-y[:,:,None]
        slope=(err*u[:,:,None]).mean(-1)/(norm(err)*norm(u)[:,:,None])
        task=F.mse_loss(curve,slope)
        if self.kind in ("NoCurve","NoRay"):task=task*0.
        truth=(h-e.detach())/(h+e.detach())
        bce=F.binary_cross_entropy_with_logits(odds,(e.detach()<h).float())
        bce=bce+F.smooth_l1_loss(merit,truth)+F.smooth_l1_loss(risk,F.relu(-truth))
        if self.kind=="NoCost":bce=bce*0.
        loss=.44*norm(base-y).mean()+.14*norm(rays[:,:,0]-y).mean()
        if self.kind=="OpenFlow":loss=loss+.56*norm(base*gain.detach()[:,:,None]-y).mean()
        else:loss=loss+.56*e.mean()
        return loss+.38*task+.025*bce


def factory(p,k):
    if k in REFIT:return H.Reader(p,k)
    return Conditional(p,k)


def launch(home,code,slot):
    import fcntl
    U.pinned(home,code)
    print("pending",slot,code,time.time(),flush=True)
    with (home/f"base49{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=U.R.read(U.V.root(home,BASE)/f"complete{slot}.json")
        assert p["slot"]==slot and p["code"]==BASE
        U.run(home,code,slot,NAMES+REFIT,factory,BASE)


if __name__=="__main__":launch(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
