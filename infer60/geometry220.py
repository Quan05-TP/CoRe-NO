"""H220. Compare, repair and intersect target error balls conditionally.

This module has no access to trajectory IDs or collection-specific constants.
All selectors run on the same predictions. Report the feasible certificate
only conditionally on its error assumptions.
"""
from . import panel217 as p,stack218 as n
from .design80 import rms,ctr
from .registry import ar,table,save
import torch
import torch.nn.functional as F


def guard(data):
    # Evaluate point reliability in observable units and a risk envelope.
    u,y,m,s,x=data
    v=u[...,:7].exp()
    cv,hold,prior,risk,energy,adjust,fit=v.unbind(-1)
    a=.65*cv+.30*hold+.03*prior+.27*risk
    a[:,0]=.21*cv[:,0]+.5*hold[:,0]+.45*risk[:,0]+.05*adjust[:,0]
    a[:,1]=.20*cv[:,1]+.3*hold[:,1]+u[:,1,10].exp()*.1+.10*adjust[:,1]
    a[:,2]=.19*cv[:,2]+.5*hold[:,2]+.45*risk[:,2]+.05*adjust[:,2]
    a[:,3:7]=.7*cv[:,3:7]+.035*prior[:,3:7]+.15*hold[:,3:7]+.8*risk[:,3:7]
    a[:,7:12]=cv[:,7:12]*.55+.004*prior[:,7:12]+.2*hold[:,7:12]+risk[:,7:12]
    a[:,p.LEG]=cv[:,p.LEG]*.28
    a[:,p.K]=.7*x[:,4].exp()+.4*x[:,6].exp()+.0002
    a[:,p.K+1]=a[:,p.K]
    a[:,p.Z]=.15
    return a.clamp(1.e-9,1.e4).log()


def controls(data):
    # Fit a separate full-level estimate when the old centered inverse wins.
    # This change never enters contrast prediction.
    u,z,m,s,x=data
    x=z.clone()
    x[:,p.LEG]+=x[:,5].mean(-1,True)
    return x


def restrict(v,m,rad,tolerance=1.,cap=2.):
    # Keep the smallest predicted ball and test each additional constraint
    # for pairwise compatibility with all currently accepted constraints.
    batch=len(v)
    row=torch.arange(batch,device=m.device)
    D=rms(v[:,:,None]-v[:,None,:])
    order=rad.masked_fill(~m,1.e8).argsort(1)
    rank=(rad<=rad.masked_fill(~m,1.e8).amin(1,True)*cap)&m
    admit=torch.zeros_like(m)
    conflict=(D>tolerance*(rad[:,:,None]+rad[:,None,:]))
    for i in order.T:
        ok=rank[row,i]&~(conflict[row,i]&admit).any(1)
        admit[row,i]=ok
    # Common scale repair for the selected family. The maximum violation of
    # the anchor center is a feasible, easily computed upper bound.
    best=order[:,0]
    repair=(D[row,best]/rad).masked_fill(~admit,0.).amax(1,True).clamp_min(1.)
    return admit,repair


def tighten(v,m,rad,alpha=1.,cap=2.,repair=True):
    admit,repair0=restrict(v,m,rad,alpha,cap)
    slope=repair0 if repair else torch.ones_like(repair0)
    bound=rad*slope
    w=n.center(v,admit,bound.square(),1.,36)
    z=n.mean(v,w)
    cert=((bound.square()-v.square().mean(-1))*w).sum(-1)+z.square().mean(-1)
    return w,cert.clamp_min(0.).sqrt(),admit.sum(1),repair0[:,0]


@torch.no_grad()
def combine(data,nets,info=False):
    X,z,m,D=p.geometry(data)
    y=controls(data)
    u,raw,_,s,x=data
    v=ctr(raw)/s[:,None,None]
    pred,r,q=[net(X,m).double()for net in nets]
    lo,hi=(pred-4.).unbind(-1)
    hi=torch.maximum(hi,lo)
    risk=.65*lo+.35*hi
    phys=guard(data)
    evidence=p.evidence(data,m).double()
    likelihood=r[...,0]+.35*r[...,1]
    reg=q[...,1]
    ranked=q[...,0]
    def soft(a,t=1.):return n.masks(-a*t,m)
    def hard(a):return F.one_hot(a.masked_fill(~m,1.e8).argmin(1),p.M).double()
    def radius(a):return a.clamp(-17.,3.).exp()
    def fitted(a,t=1.,b=2.,safe=True):return tighten(v,m,radius(a),t,b,safe)
    # Ratios of comparable response error estimates carry the decision.
    # Center additive log offsets separately when model families disagree.
    fix=.82*risk+.18*phys
    lin=.70*risk+.30*phys
    fixed,cert,cnt,adj=fitted(fix)
    learned,cert0,cnt0,adj0=fitted(risk)
    full,cert1,cnt1,adj1=fitted(hi)
    uncertain=soft(fix,2.)
    direct=soft(-likelihood)
    score=soft(-ranked)
    mismatch=phys.masked_fill(~m,1.e6).amin(1)
    hard_prior=hard(phys)
    hard_risk=hard(risk)
    # Estimated evidence of genuine propagation. When none of the generators
    # fit, let the spatial estimate and the zero response compete explicitly.
    cost=phys[:,:p.K].masked_fill(~m[:,:p.K],1.e6)
    j=cost.amin(1)
    ks=phys[:,p.K]
    gate=((j-ks)*3.).sigmoid()[:,None]
    rel=(hi-lo).clamp_max(4.)
    chosen=hard_risk.argmax(1)
    sel=lambda a:a.gather(1,chosen[:,None])
    margin=sel(rel)
    # The low-dimensional relative displacement is left unconstrained
    # outside the intersection as a strong averaging comparator.
    agree=soft(fix,5.)
    active=soft(fix+.12*reg,5.)
    prior=soft(phys,4.)
    conservative=soft(risk,5.)
    alt=soft(lin,4.)
    rough=.44*direct+.33*score+.23*conservative
    limit=(gate*.8+(.4*margin-.35).clamp(0.,.25)).clamp_max(.9)
    out={
      "Intersection":fixed,"Pure":learned,"Tail":full,"Gate":(1.-limit)*fixed+limit*rough,
      "Physics":prior,"Evidence":soft(evidence,4.),"Direct":direct,"Rank":score,"RankLoss":soft(reg,2.),
      "MeanRisk":soft(risk,2.),"Sharp":conservative,"Smoothed":soft(fix,2.),"Hard":hard_risk,
      "Agreement":agree,"Active":active,"SoftPrior":alt,"MinPhysical":hard_prior,
      "RegMix":soft(risk+.12*reg,4.),"TopRank":soft(-ranked,2.),"Robust":(1.-limit)*agree+limit*rough,
      "Rough":rough,"Margin":(1.-limit)*active+limit*rough,"Low":soft(lo,5.),"Upper":soft(hi,5.),
      "Greedy":fitted(fix,.8,1.5,False)[0],"Wide":fitted(risk,1.5,5.,True)[0],
      "OnlyCov":fitted(phys)[0],"Ban":fitted(lin)[0],"EvidenceMix":soft(.7*risk+.3*evidence,5.),
      "Cross":soft(.7*risk+.3*phys+.1*reg,3.),
      "Fit":(1.-gate)*prior+gate*rough,
      "Slope":(1.-gate)*alt+gate*rough,"Boundary":(1.-gate)*fixed+gate*rough,
      "Global":.34*direct+.33*score+.33*soft(fix,3.),
      "Fixed":.5*(direct+score),"OnlyNow":soft(evidence,2.),"Lowest":hard(evidence)
    }
    weights=torch.stack(list(out.values()),1)
    assert (weights.sum(-1)-1.).abs().amax()<1.e-6 and weights.min()>-1.e-10
    answers=weights@y
    assert answers.isfinite().all()
    if info:return answers,list(out),weights,torch.stack((cert,cnt,adj,cert0,cnt0,adj0,cert1,cnt1,adj1,gate[:,0],margin[:,0]),-1)
    return answers,list(out)
