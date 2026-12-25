"""Can measured increments on one flank be predicted from the other three?

Evaluate *held-out* posterior-predictive risk for each flank of the mask.
Marginalize the motion channel with that entire flank removed. Compute
all four marginal posteriors by precision downdates. The same fits also
give an estimate of how much the eligible motion laws disagree in the
unmeasured center, even when external cross-prediction succeeds.
"""
import numpy as np
import torch
from . import plume, vertical, physics
from transport28 import ambiguity as A


def geometry(mode):
    sites,g=physics.graph(mode)
    n=len(g)
    groups=np.argmax(np.concatenate([sites[:n,:2]-9.5,9.5-sites[:n,:2]],1),1)
    order=np.argsort(groups,kind="stable")
    count=tuple(np.bincount(groups))
    assert len(count)==4 and min(count)>=2
    return g[order],order,count


def build(mode,device,locked=False):
    g,o,counts=geometry(mode)
    n=len(g)
    laws=[u for u in plume.families(mode,1. if locked else .53)
          if u[0][1]!=1. or u[0][0]==0]
    m=len(laws)
    laws.extend(u for u in vertical.families(mode,locked)
                if u[0][1]!=8. and (u[0][4]==0. or u[0][2]==5.5))
    settings,p,d,f=zip(*laws)
    p=np.asarray(p)[:,o][:,:,o]
    # If P is the joint precision, the conditional residual on J equals
    # inv(P_JJ) (Px)_J and its quadratic form is (Px)_J' inv(P_JJ) (Px)_J.
    matrices=[]
    volumes=[]
    a=0
    for l in counts:
        block=p[:,a:a+l,a:a+l]
        c=np.linalg.inv(block)
        matrices.append(c)
        volumes.append(-np.linalg.slogdet(c)[1])
        a+=l
    def mk(r):return torch.as_tensor(np.ascontiguousarray(r),device=device,dtype=torch.double)
    def flat(r):return mk(r.transpose(1,0,2).reshape(n,-1))
    prior=np.repeat(-np.log([m,len(laws)-m]),[m,len(laws)-m])
    return (mk(g.T),flat(p),mk(d),flat(np.asarray(f)[:,o]),mk(prior),
            m,counts,tuple(map(mk,matrices)),tuple(map(mk,volumes)))


def estimate(x,bank,temp=.32):
    g,p,d,f,prior,m,counts,matrices,volumes=bank
    dx=x.double()@g
    b,n=dx.shape
    r=dx.square().mean(1,keepdim=True).clamp_min(1.e-40).sqrt()
    a=dx/r
    raw=(a@p).reshape(b,-1,n)
    e=(raw*a[:,None]).sum(2)
    log=lambda t,k:k*(t/k).clamp_min(1.e-14).log()
    score=-.5*(d+log(e,n))
    w=torch.softmax(temp*score+prior,1)
    diag=[]
    for k,h,z,q,j in zip(counts,matrices,volumes,raw.split(counts,2),a.split(counts,1)):
        err=(q.transpose(0,1)@h).transpose(0,1)
        cond=(q*err).sum(2)
        # Remove the k-held measurements and their marginal information.
        # det(S_oo) = det(S) det(P_JJ).
        ll=-.5*(d+z+log(e-cond,n-k))
        post=torch.softmax(temp*ll+prior,1)
        residual=(post[:,:,None]*err).sum(1)
        scale=j.square().mean(1,keepdim=True)
        ratio=residual.square().mean(1,keepdim=True)
        gain=(scale-ratio)/(scale+ratio+.05)
        diag.append(gain)
    gain=torch.cat(diag,1)
    u=(a@f).reshape(b,-1,16)
    pred=(u*w[:,:,None]).sum(1)
    power=(u.square().mean(2)*w).sum(1,keepdim=True)
    signal=pred.square().mean(1,keepdim=True)
    snr=signal/(power+.006)
    consensus=(u*pred[:,None]).mean(2)
    agree=(w*(consensus>.5*signal).double()).sum(1,keepdim=True)
    return A.bounded(pred*r,r*1.25),torch.cat([gain,snr,agree,w[:,m:].sum(1,keepdim=True),
                                                power,signal,score.amax(1,keepdim=True)],1)
