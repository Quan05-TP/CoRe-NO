"""Signed band-response transfer with a blocked transport challenge.

All computations are on the exterior or a single paid packet. There are
no system IDs, target responses or next-query measurements in this file.
"""
import torch
from . import operator105 as op,bridge89 as b,controls85 as c,rule84 as r
from .design80 import ctr,rms
from .bands114 import masks

NAMES=("Transport","NoCaution","FixedHalf","ScalarSteps","NoShift","Passive","NoSlope",
       "NoSlopeFit","Naive","KernelBase","DampOnly","NoState","Original","Signed",
       "Half","Static","Prior","OnlyBand","All","NoGate","NoAdapt","Mild",
       "Severe","Double","Quarter","Defer","Strict","Stable","Core","Raw")
INFO=("rate","uncertain","mismatch","support","outside","blocked","gain",
      "coverage","decrease","change","confidence","recover")
EPS=1.e-30


def dot(x,y):return (x*y).mean(-1)


def clip(x):return x.clamp(0.,1.)


def bands(x,P):
    return torch.einsum("...d,kdj->...kj",x,P)


def law(z,scale,context,truth,family,g):
    # Directional regression for a corner not used by the predictors.
    # Normalize each by the exterior change RMS. Split the full series
    # into blocks rather than treating its 20 windows as distinct draws.
    sim,trust,jump,ext=r.weights(context)
    P=masks(z.device)
    R=family/scale[...,None,None]
    R=ctr(R)*(1.55/rms(ctr(R))).clamp_max(1.)[...,None]
    f0=bands(R,P)
    t0=bands(truth,P)
    # Support in the actual unsquared RMS metric using tangent scores
    # and bounded reweighting across low-mass events.
    h=rms(truth)
    prior=scale[:,:20]
    weight=prior/(prior.mean(1,True)+.22*prior)
    w=weight[:,None]*(.50+10.*sim)
    w=w/w.sum(-1,True).clamp_min(EPS)
    f=f0[:,:20]
    target=t0[:,:,None]
    denom=(h+.12*h.mean(1,True)).clamp_min(.015)
    xx=dot(f,f)/denom[...,None,None]
    xy=dot(f,target)/denom[...,None,None]
    yy=dot(target,target)/denom[...,None,None]
    def each(x):
        u=w[...,None,None]*x[:,None]
        return u.unflatten(2,(4,5)).sum(3)
    X,Y,T=map(each,(xx,xy,yy))
    # Extrapolation uses the dispersion of the deleted-corner
    # moment estimates, with extra ridge at low first-stage power.
    A=X.sum(2)
    B=Y.sum(2)
    C=T.sum(2)
    ridge=.022*(C+.08*C.sum(-1,True))+.00004
    response=B/(A+ridge)
    deleted=(B[:,:,None]-Y)/(A[:,:,None]-X+.8*ridge[:,:,None])
    noise=(deleted-response[:,:,None]).square().mean(2).sqrt()*1.73
    gain=(2.*B-A)/(C+.03*C.sum(-1,True)+.0001)
    # Penalize a poor match to the prior recording at the decision.
    # Zero remains feasible when the projected moment has weak support.
    align=B/((A+ridge)*(C+ridge)).sqrt()
    lower=(response-.56*noise).clamp(0.,1.22)
    support=(gain-.27*noise-.20*(1.-trust[...,None,None])).clamp(-1.4,.98)
    p=(4.*support).softmax(2)
    y=f0[:,20:]
    mean=(p[...,None]*y).sum(2)
    signed=(p[...,None]*y*response.clamp(-.56,1.32)[...,None]).sum(2)
    value=(p[...,None]*y*lower[...,None]).sum(2)
    strength=(p*align.clamp(0.,1.)).sum(2)
    scatter=(p*noise).sum(2)
    return dict(response=response,noise=noise,p=p,mean=mean,trust=trust,jump=jump,
               ext=ext,score=support,amplitude=strength,bound=scatter,
               value=value,signed=signed,obs=y)


def evaluate(args,kn,core,views,donor):
    x,g,k,f,u,t=args
    z,scale,context,meta,truth,raw=x
    unit=scale[:,20:]
    q=unit[...,None]
    rough=context[:,20:,9]
    shock=context[:,20:,6]
    raw,ds=b.evaluate(*args,donor)
    field=op.spatial(x,g,k,raw,ds,core,*kn,donor)
    base=field[0]
    primary=op.component(views,base)
    smooth=kn[0][:,:,0]
    near=float(g==4)
    akr=z[:,:,0,4]*scale[...,None]
    prior=z[:,:,0,0]*scale[...,None]
    hist=z[:,:,0,3]*scale[...,None]
    ker=k[:,:,c.BASIC.index("Kriging")].double()
    bank=ctr(torch.stack((donor,smooth,akr,prior,hist,ker),2))
    a=law(z,scale,context,truth,bank,g)
    P=masks(z.device)
    band=bands(base/q,P)
    scale0=a["amplitude"]
    trust=a["trust"]
    quality=kn[1][:,20:,7].clamp(0.,1.)
    evidence=clip((scale0-.08)/.55)
    issue=clip((ds[...,4]-.54)/.43)
    stale=clip((a["jump"]-1.)/2.55)
    # Uncertainty in poorly observed bands is distinct from disagreement
    # with past dynamics. Keep smooth extrapolants when independent
    # exterior likelihood supplies evidence for a long correlation length.
    match=(.22+.78*trust)[...,None]
    fact=torch.maximum(evidence*match,quality[...,None])
    adverse=clip((shock-1.26)/.78)*clip((rough+.93)/.81)
    lost=issue*clip((ds[...,8]-.69)/.29)
    decay=1.-(1.-lost)*(1.-stale*adverse)*(1.-.7*issue*adverse)
    caution=decay[...,None]*(1.-fact)
    go=clip((scale0-.21)/.63)*match*clip(1.-a["bound"])
    ratio=clip((quality-.52)/.43)
    keep=clip((ds[...,4]-.11)/.24)
    step=keep[...,None]*(1.-.80*ratio[...,None])*(.14+.67*go)
    current=a["value"]
    def apply(value=current,step=step,caution=caution,order=0,location=band):
        shape=location*(1.-.92*caution)[...,None]
        adj=shape+(value-shape)*step[...,None]
        loc=ctr(adj.sum(-2)*q)
        return op.component(views,loc,order)
    zero=step*0.
    one=zero+1.
    primary2=apply()
    no_shift=apply(caution=lost[...,None]*(1.-evidence))
    inactive=apply(step=zero)
    direct=apply(caution=zero)
    mean=apply(a["mean"])
    signed=apply(a["signed"])
    smooth0=apply(location=bands(smooth[:,20:]/q,P))
    scalar=apply(step=step.mean(-1,True),caution=caution.mean(-1,True))
    soft=.5*primary+.5*primary2
    only=apply(step=one)
    naive=apply(a["mean"],one,zero)
    prior=apply(location=bands(prior[:,20:]/q,P))
    fixed=apply(step=.5*one)
    passive=ctr(((1.-.92*caution)[...,None]*band*(1.-step[...,None])+
                 step[...,None]*current).sum(-2)*q)
    clipped=apply(step=clip(step*2.))
    safe=apply(caution=clip(1.8*caution))
    conservative=apply(caution=.6*caution)
    first=apply(step=step*step.new_tensor([0.,1.,1.]))
    all0=apply(a["signed"],one,zero)
    alt=apply(step=step*.25,caution=.25*caution)
    no=apply(order=1)
    stable=apply(step=step*go)
    quiet=apply(step=zero,caution=decay[...,None].expand_as(step))
    strict=apply(step=step*trust[...,None],caution=clip((1.-match)*adverse[...,None]+caution))
    raw=apply(location=bands(b.cast(donor,scale)[:,20:]/q,P))
    out=ctr(torch.stack((primary2,direct,fixed,scalar,no_shift,passive,first,mean,
       naive,smooth0,inactive,no,primary,signed,soft,base,prior,only,all0,apply(step=.3*one,caution=zero),
       op.component(views,ctr(donor[:,20:])),conservative,safe,clipped,alt,quiet,strict,stable,
       op.component(views,0.*base),raw),2))
    info=torch.stack((step.mean(-1),a["bound"].mean(-1),a["jump"],trust,
                    adverse,lost,scale0.mean(-1),go.mean(-1),caution.mean(-1),
                    rms(primary2-primary)/unit,quality,views["w"]),-1)
    assert out.shape[2:]==(len(NAMES),16) and info.size(-1)==len(INFO)
    assert out.isfinite().all() and info.isfinite().all()
    return out,info
