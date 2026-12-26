"""Conditional gains for individual spatial contrasts.

Predict weights of a small bank of signed linear operators. Estimate
disagreement away from the operators' mean. Allocate different gains to
different orthogonal output contrasts. Every mixture is specific to one
exterior history. All conditioning features are sign-even.
"""
from pathlib import Path
import sys
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from interval46 import baseline as B,geometry as G,transport as T
from continuum25.numerical import dct
from . import runner as U

BASE="ed155d181c73fd59add729850c7443e7b0e937ccb0d90f03826251fca03c8cfe"
PRIMARY="Concord"
NAMES=(PRIMARY,"NoLaw","Scalar","NoTangent","NoPhase","Direct","NoCosts")
REPLAYS=("Common","Physics","Adaptive","Damped","Retain")


def embedding(p):
    # Fixed contrasts between opposed or adjacent exterior sites.
    x=np.asarray(G.points(p))
    a,b=np.triu_indices(25,1)
    v=x[b]-x[a]
    r=np.linalg.norm(v,axis=1)
    # Simultaneous reversal of an unordered pair is immaterial for
    # these even tensors. Off-time ordered moments are kept separately.
    bins=np.array([0.,1.01,1.5,2.1,3.2,5.,8.,10.9,11.5,12.5,16.,32.])
    masks=[(r>=i)&(r<j)for i,j in zip(bins[:-1],bins[1:])]
    w=[]
    for m in masks:
        z=m/max(1,m.sum())
        u=v/r[:,None]
        for y in [z,z*(2*u[:,0]**2-1),2*z*u[:,1]*u[:,0],z*u[:,0],z*u[:,1]]:
            w.append(y)
    return a,b,np.stack(w,axis=1).astype("f")


class Study(B.Objective):
    def __init__(self,layout,kind):
        super().__init__()
        assert kind in NAMES
        self.kind=kind
        self.mode="Main"
        self.laws=T.Library(layout)
        a,b,w=embedding(layout)
        self.register_buffer("u",torch.as_tensor(a,dtype=torch.long))
        self.register_buffer("v",torch.as_tensor(b,dtype=torch.long))
        self.register_buffer("design",torch.as_tensor(w))
        self.register_buffer("basis",dct())
        self.register_buffer("tri",torch.triu_indices(9,9))
        self.path=nn.Linear(125,6*48,bias=False)
        self.features=nn.Sequential(nn.Linear(35+55*6+45*3+8,256),
                             nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,192),nn.SiLU())
        self.selection=nn.Linear(192,3*16*10)
        self.guard=nn.Linear(192,48)
        self.quality=B.block(192+3*9,128,12)
        self.direct=B.block(125,256,48)if kind=="Direct"else None
        self.register_buffer("bias",torch.tensor([1.,0.,.0,.0,.0,.0,.0,.0,.0,-.65]))

    def evidence(self,b,summary,modal):
        # Pair autocorrelations and time-asymmetric phase relations.
        a=b.index_select(2,self.u)
        v=b.index_select(2,self.v)
        z=a*v
        phase=a[:,3]*v[:,4]-a[:,4]*v[:,3]
        if self.kind=="NoPhase":phase=phase*0.
        desc=(torch.cat([z,phase[:,None]],1)@self.design).flatten(1)
        # The pair of changes can reveal renewal without identifying
        # future phase. No amplitude in the original units is available.
        u=b[:,3]
        v=b[:,4]
        sharp=torch.cat([b.mean(2).square(),(u*v).mean(1,True),
                         u.abs().mean(1,True),v.abs().mean(1,True)],1)
        gram=modal@modal.transpose(2,3)/16.
        ti=self.tri
        features=torch.cat([summary,desc.asinh(),
                      gram[:,:,ti[0],ti[1]].flatten(1).asinh(),sharp],1)
        return self.features(features)

    def dispatch(self,x):
        b,scale=B.normalize(x)
        _,_,post,raw,safe,summary,_,power,_=self.laws.evaluate(b)
        if self.kind=="NoLaw":
            post=post*0.
            raw=raw*0.
            safe=safe*0.
            summary=summary*0.
            power=power*0.
        # Disagreement at the same orthogonal coordinate. The extra
        # linear paths are learned filters operated on normalized levels
        # and changes. A path may use all 75 readings, no other history.
        bank=self.path(b.flatten(1)).reshape(len(b),3,6,16)
        if self.direct is not None:
            window=b.flatten(1)
            z=.5*(self.direct(window)-self.direct(-window))
            bank=torch.cat([bank[:,:,:5],z.reshape(len(b),3,1,16)],2)
        candidates=torch.cat([post[:,:,None],raw[:,:,None],safe[:,:,None],bank],2)
        transform=candidates@self.basis
        feat=self.evidence(b,summary,transform.detach())
        logits=self.selection(feat).reshape(len(b),3,16,10)+self.bias
        c=transform.transpose(2,3)
        logscale=self.guard(feat).reshape(len(b),3,16)
        if self.kind=="Scalar"or self.mode=="Common":
            logits=logits.mean(2,True).expand_as(logits)
            logscale=logscale.mean(2,True).expand_as(logscale)
        prob=logits.softmax(-1)
        weights=prob[:,:,:,:9]
        center=(weights*c).sum(-1)
        radius=((c-center[:,:,:,None]).square()*weights).sum(-1)+prob[:,:,:,9]*center.square()
        # A diagonal shrinkage, equal to an ordinary gain if disagreement
        # vanishes. Penalize disagreement more if the exterior warrants it.
        confidence=center.square()/(center.square()+radius+.0004)
        lam=logscale.sigmoid()
        shrink=1.-lam*(1.-confidence)
        if self.kind=="Scalar"or self.mode=="Common":
            shrink=shrink.mean(-1,True).expand_as(shrink)
        if self.kind=="NoCosts":shrink=shrink*0.+1.
        actions=center*shrink
        pred=actions@self.basis.T
        peak=prob.amax(-1)
        stats=torch.stack([center.square().mean(2),radius.mean(2),confidence.mean(2),lam.mean(2),
              peak.mean(2),weights[:,:,:,:3].sum(3).mean(2),power,
              pred.square().mean(-1),(post*pred).mean(-1)],2)
        val=self.quality(torch.cat([feat.detach(),stats.detach().asinh().flatten(1)],1))
        odds,merit,regret,potential=val.reshape(len(b),3,4).unbind(2)
        cost=F.softplus(regret)
        if self.mode=="Adaptive":pred=((weights[:,:,:,3:]*c[:,:,:,3:]).sum(-1)*shrink)@self.basis.T
        if self.mode=="Physics":pred=((weights[:,:,:,:3]*c[:,:,:,:3]).sum(-1)*shrink)@self.basis.T
        if self.mode=="Damped":pred=pred*(.12+.88*potential.sigmoid())[:,:,None]
        if self.mode=="Retain":pred=pred*(merit>.25*cost)[:,:,None]
        return pred,scale,odds,merit,cost,potential,center,radius,shrink

    def estimate(self,x):return self.dispatch(x)[:2]

    def loss(self,v,_):
        pred,s,odds,merit,cost,value,center,radius,shrink=self.dispatch(v[:,:75])
        y=v[:,75:].reshape(-1,3,16)/s
        e=((y-pred).square().mean(-1)+1.e-5).sqrt()
        h=(y.square().mean(-1)+1.e-5).sqrt()
        goal=(h-e.detach())/(h+e.detach())
        win=(e.detach()<h).float()
        q=F.binary_cross_entropy_with_logits(odds,win)
        q=q+F.smooth_l1_loss(merit,goal)+F.smooth_l1_loss(cost,F.relu(-goal))
        q=q+F.smooth_l1_loss(value.sigmoid(),goal.clamp(0.,1.))
        # At zero change, use the tangent to the square root as a
        # separable upper bound on excess smoothed spatial RMS. Optimize
        # the contraction holding candidate amplitudes fixed. The extra
        # smoothing keeps a near-zero target from dominating this bound.
        obs=y@self.basis
        signal=center.detach()*shrink
        norm=2.*(h.square()+.04**2).sqrt()
        tangent=((signal*(signal-2.*obs)).mean(2)/norm).mean()
        if self.kind=="NoTangent"or self.kind=="NoCosts":tangent=tangent*0.
        return e.mean()+.065*q+.35*tangent


def launch(home,code,slot):
    import fcntl,time
    U.pinned(home,code)
    print("pending",slot,code,time.time(),flush=True)
    with (home/f"base47{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        parent=U.R.read(U.V.root(home,BASE)/f"complete{slot}.json")
        assert parent["slot"]==slot and parent["code"]==BASE
        U.run(home,code,slot,NAMES,Study,BASE)


if __name__=="__main__":launch(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
