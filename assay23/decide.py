"""Learn to keep, refuse or reverse transport along a signed path.

An inward extension is not a direct measurement. On the segment from
the local prediction to its transported value, differentiate risk at
several possible amounts of propagation. Fit a finite positive law on
signed target offsets and perpendicular distances. The same convex
potential supplies the step size and a prediction of the risk change.
Train the decision on detached comparisons with observed training
outcomes. Never feed a test label to this rule or mix sensor layouts.
"""
from functools import lru_cache
import torch
from torch import nn
from observatory.h15.source import rms
from observatory.h22 import reveals
from . import extension as X, origin as O

RULES=("ResolvePath","FixedPath","RejectPath","BlindPath","SwitchPath","SamePath",
       "RandomPath","FlatPath","InvertPath","ExtendedRange","QuietPath","LostPath")
VIEWS={"BlindPath":"Rewire","SwitchPath":"NoHarmonic","SamePath":"NoAverage",
       "RandomPath":"Exchange","LostPath":"BreakChain"}


def law(a,b,z,w):
    # Distances on a line. a [B,K], b [B,K] strictly positive.
    # z [B,J], w [B,K]. Return expected change in RMS and derivatives.
    t=z[:,:,None]-a[:,None,:]
    s=(t.square()+b[:,None,:].square()).clamp_min(1.e-12).sqrt()
    h=(a.square()+b.square()).clamp_min(1.e-12).sqrt()
    return ((s-h[:,None])*w[:,None]).sum(-1),((t/s)*w[:,None]).sum(-1)


def minimum(a,b,w,lo=0.,hi=1.,count=11):
    # A one-dimensional monotone score, closed segment, ties toward zero.
    l=torch.full_like(a[:,:1],float(lo))
    r=torch.full_like(l,float(hi))
    left=law(a,b,l,w)[1]>=0.
    right=law(a,b,r,w)[1]<=0.
    for _ in range(count):
        x=(l+r)*.5
        k=law(a,b,x,w)[1]<0.
        l=torch.where(k,x,l)
        r=torch.where(k,r,x)
    mid=(l+r)*.5
    return torch.where(left,l*0.+lo,torch.where(right,r*0.+hi,mid))


def target(y,u,d):
    # y, u, d [B,16], all in the same physical units.
    # Costs are changes relative to the observed local prediction,
    # divided by a common positive, prediction-dependent scale.
    q=(rms(d)+.055*rms(u)+1.e-6)
    e=y-u
    h=d/rms(d)
    centre=(e*h).mean(1,keepdim=True)
    a=centre/q
    b=rms(e-centre*h)/q
    return a,b,rms(d)/q


class Decision(X.Extend):
    def __init__(self,mode,d,kind="ResolvePath",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        super().__init__(mode,d,VIEWS.get(kind,"Extend"),h,k,depth)
        self.decision_rule=kind
        self.convex=nn.Sequential(nn.Linear(52+16+h*2+10,96),nn.SiLU(),
                       nn.Linear(96,64),nn.SiLU(),nn.Linear(64,24))
        # Eight signed conditional centers in a coordinate where one
        # unit is approximately the size of all proposed transport.
        self.convex[-1].weight.data.mul_(.18)
        self.convex[-1].bias.data.zero_()
        self.register_buffer("axis",torch.tensor([-4.,-1.,-.25,.16,.7,1.,1.8,4.]))
        self.register_buffer("points",torch.tensor([-.5,0.,.25,.5,.75,1.,1.5]))

    def decide(self,z):
        f,v,w,h,r,info,p,mass=self.map_state(z)
        x=f[:,self.central]
        s=v[:,self.central]-x
        y=x+s
        qc=torch.cat((r,w,mass[:,-1:],mass.amax(1,keepdim=True),x.mean(1,keepdim=True)/r,
          y.mean(1,keepdim=True)/r,rms(s)/r,rms(x)/r,rms(y)/r,
          (x*s).mean(1,keepdim=True)/(rms(x)*rms(s)+.0001*r*r)),1)
        feat=torch.cat((info,p,h.mean(1),h.square().mean(1).clamp_min(1.e-8).sqrt(),qc),1).detach()
        a,b,c=self.convex(feat).chunk(3,1)
        a=a*1.25+self.axis
        b=nn.functional.softplus(b)+.02
        weights=c.softmax(-1)
        size=(rms(s)/(rms(s)+.055*rms(x)+1.e-6)).detach()
        with torch.no_grad():
            limits=(-.5,1.5)if self.decision_rule=="ExtendedRange"else (0.,1.)
            # The search axis in distance units has a trace-specific length.
            chosen=minimum(a/size,b/size,weights,*limits)
            if self.decision_rule=="FixedPath":chosen=chosen*0.+.5
            if self.decision_rule=="RejectPath":chosen=chosen*0.
            if self.decision_rule=="InvertPath":chosen=1.-chosen
            if self.decision_rule=="FlatPath":chosen=chosen*0.+1.
            if self.decision_rule=="QuietPath":chosen=chosen*.60
            risk=law(a,b,size*torch.cat([chosen,torch.ones_like(chosen)],1),weights)[0]
        full=f+(v-f)*chosen
        return (full,self.trust(feat),f,mass,v,torch.cat([chosen,size,-risk],1),
                a,b,weights)

    def estimate(self,z):return self.decide(z)[:4]


def loss(m,z,y,n):
    v,c,f,p,w,action,A,B,W=m.decide(z)
    r=rms(z[:,:8]-z[:,8:16])
    err=reveals.joint_error
    a=v[:,m.central]
    t=y[:,:16]
    def full(pred):
        q=pred[-n:].view(n,5,100)
        true=y[-n:,16:516].reshape_as(q)
        return err(pred[:,m.central],t,r)+.29*err(q,true,r[-n:,None])+.0725*err(
            q[:,2:]-q[:,1:-1],true[:,2:]-true[:,1:-1],r[-n:,None])
    # Both path ends must be trained even if they are seldom selected.
    obj=.48*full(v)+.26*full(f)+.26*full(w)
    u=O.other(v.detach().view(len(v),5,100)[:,-2,m.central-400],a.detach(),t)
    obj=obj+.028*((c[:,:6]-u).square().mean()+
        nn.functional.binary_cross_entropy_with_logits(c[:,6:],(u>0.).float()))
    x=f.detach()[:,m.central]
    centre,width,size=target(t,x,w.detach()[:,m.central]-x)
    probes=size*torch.cat((m.points[None].expand(len(z),-1),action[:,:1]),1)
    truth,slope=law(centre,width,probes,torch.ones_like(centre))
    curve,grad=law(A,B,probes,W)
    return obj+.13*((truth-curve).square()+.7*(slope-grad).square()).mean()
