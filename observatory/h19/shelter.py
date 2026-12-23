"""A learned set of compatible joint responses with a conservative action.

Estimate four candidate fields as in Scenarios. Bounding adversarial
contamination by alpha permits a common (1-alpha) share of the
posterior mean, and up to alpha mass assigned to any candidate.
Use the entire central field to form a separation direction and a
single weight vector for all hidden depths, including the forecast.

Guarantees apply to this empirical hull. The prior can miss the truth.
Measure coverage violations rather than inferring membership.
"""
import contextlib
import torch
from torch import nn
from . import scenarios as S


def fit_hull(q,w,alpha,steps=5,track=False):
    # q [b,m,16], w [b,m], alpha [b,1]. Find the least-norm convex
    # mixture by line searches on the Gram matrix. Tangent propagates
    # derivatives through the same line searches. Discrete vertex choices
    # are constant on each open branch.
    mu=S.combine(q,w)
    c=mu[:,None]*(1.-alpha[:,None])+alpha[:,None]*q
    with (contextlib.nullcontext() if track else torch.no_grad()):
        gram=c@c.transpose(1,2)
        u=w.clone()
        for _ in range(steps):
            val=(u[:,None]@gram).squeeze(1)
            j=val.argmin(1,keepdim=True)
            # scatter avoids a data-dependent GPU to CPU read.
            target=torch.zeros_like(u).scatter_(1,j,1.)
            dist=(val*u).sum(-1,keepdim=True)
            low=val.gather(1,j)
            high=gram.diagonal(dim1=1,dim2=2).gather(1,j)
            ratio=((dist-low)/(dist+high-2.*low).clamp_min(1.e-16)).clamp(0.,1.)
            u=u+ratio*(target-u)
    # For an approximate projection choose the optimal length along
    # its direction. This gives nonnegative worst improvement even if
    # there was insufficient time to converge to the true projection.
    p=w*(1.-alpha)+u*alpha
    a=S.combine(q,p)
    m=(c*a[:,None]).sum(-1).amin(-1,keepdim=True)
    den=(a*a).sum(-1,keepdim=True)
    scale=(m/den.clamp_min(1.e-16)).clamp(0.,1.)
    return p,scale,c


class Shelter(S.Scenarios):
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,kind,data,h,k)
        self.cover=nn.Linear(h,1)
        self.cover.weight.data.mul_(.065)
        self.cover.bias.data.fill_(-.29)

    def solve(self,h,scale,full):
        v,w=self.candidate(h,scale,full)
        samples=v.mean(1)
        a=samples[:,:,self.central]if full else samples
        t=self.cover(h.mean(1)).sigmoid()
        alpha=.10+.80*t
        if self.rule in ("Fixed","Deferred")or self.action=="fixed":alpha=0.*t+.44
        if self.rule=="All"or self.action=="all":alpha=0.*t+1.
        if self.rule=="Mean"or self.action=="mean":alpha=0.*t
        if self.action=="invert":alpha=1.-alpha
        p,dist,hull=fit_hull(a,w,alpha,0 if self.rule=="Shrink"or self.action=="shrink"else 5,
                             track=self.rule=="Tangent")
        if self.action=="noscale":dist=torch.ones_like(dist)
        if self.action=="median":p,dist=S.median(a,w),torch.ones_like(dist)
        out=(v*(p*dist)[:,None,:,None]).sum(2)
        return out,samples,w,p*dist,hull

    def support(self,z):
        y,_,_,_,hull=self.solve(*self.encode(z),False)
        a=y.mean(1)
        return ((2.*hull-a[:,None])*a[:,None]).mean(-1).amin(-1,keepdim=True)

    def infer(self,h,scale,full):
        return self.solve(h,scale,full)[:4]

    def learning(self,z,y,count):
        h,s=self.encode(z)
        a,q,w,p,hull=self.solve(h,s,True)
        v=a.mean(1)
        truth=y[:,:16]
        score=S.energy(q[:,:,self.central],w,truth)
        aux=S.energy(q[-count:],w[-count:],y[-count:,16:516])
        loss=(score/(.22+s.flatten())).mean()+.47*(aux/(.22+s[-count:].flatten())).mean()
        if self.rule=="Point":loss=loss*0.
        # Deferred fits a point forecast and energy score with no path
        # selection in the loss. At inference the same robust decision
        # as Joint is applied to the learned candidate set. The cover
        # radius has no supervised gradient here, so use a fixed one.
        if self.rule=="Deferred":v=S.combine(q,w)+0.*v
        return v,.69*loss
