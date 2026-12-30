"""Exterior replays for one query. No physical condition or interior labels.

Covariances, phase observations, uncertainty and response estimates share
one observation basis. A leave-region-out score learns how to use them.
"""
from functools import lru_cache
import numpy as np,torch
from . import shell75 as s,layout74 as l,operator75 as op
from .passage import factor
EPS=1.e-28
ctr=s.center
rms=s.rms


@lru_cache(None)
def meanfield(g,j,device):
    # Estimate absolute increments including the spatial DC. Compare
    # stationary zero-mean, unknown-offset and observed-mean assumptions.
    xy=s.sensor(g,j)[0]
    xy=xy[:9]if j==-1 else xy
    n=len(xy)
    mat=s.shell(np.vstack((xy,l.CORE)))
    idx=np.arange(n)
    mat[:,idx,idx]+=np.array([r[2]for r in s.LAWS])[:,None]
    w,ld,m,res=factor(mat,n)
    p=w.transpose(0,2,1)@w
    one=p.sum(1)/p.sum((1,2))[:,None]
    free=m+(1.-m.sum(-1))[...,None]*one[:,None]
    unit=np.eye(n)-1./n
    return (s.array(m.transpose(0,2,1),device),
            s.array(free.transpose(0,2,1),device),s.array(p.reshape(-1,n*n).T,device),
            s.array(ld,device),s.array(res.mean((1,2)),device))


def predict(q,coef):
    return (q@coef.permute(1,0,2).reshape(q.size(-1),-1)).unflatten(-1,(-1,16))


def infer(g,j,v,history):
    b=s.bank(g,j,v.device)
    q=v[...,b.a].double()-v[...,b.b].double()
    x=q@b.d
    ell,scale=b.evidence(x)
    mid=(v[...,b.a].double()+v[...,b.b].double())*.5@b.d
    level=b.evidence(mid)[0]
    old=(v[...,9:18].double()-v[...,:9].double())
    pilot=s.bank(g,-1,v.device)
    prev=pilot.evidence(old@pilot.d)[0]
    contrast=(x.square().mean(-1,True)+EPS).sqrt()
    phase=(ctr(old)*ctr(q[...,:9])).mean(-1,True)/(rms(ctr(old))*rms(ctr(q[...,:9]))).clamp_min(EPS)[...,None]
    ratio=(rms(ctr(old))+1.e-14)/(rms(ctr(q[...,:9]))+1.e-14)
    fields=meanfield(g,j,v.device)
    m,free,p,det,dc=fields
    sc=((q[...,None]*q[...,None,:]).flatten(-2)@p).clamp_min(EPS)
    raw=-.5*(det+len(b.a)*(sc/q.square().sum(-1,True).clamp_min(EPS)).log())
    raw=raw-raw.amax(-1,True)
    if history is None:
        return ell,raw
    # Robust evidence from *other* corners can be different per window.
    past,stat=history
    aux=.5*(prev.clamp_min(-14.)+level.clamp_min(-14.))
    a=(.42*(ell+past.clamp_min(-16.))).softmax(-1)
    w=(.50*raw+.36*stat.clamp_min(-18.)+.20*aux).softmax(-1)
    v1=(.64*ell+.45*past.clamp_min(-20.)+.30*aux).softmax(-1)
    w2=(.56*ell+.30*aux).softmax(-1)
    def avg(weights,val):return (weights[...,None]*val).sum(-2)
    mat=b.response(x)
    basic=avg(a,mat)
    act=avg(v1,mat)
    statpred=avg(w,predict(q,m))
    const=avg(a,predict(q,free))
    now=avg(w2,mat)
    memory=avg(past.softmax(-1),mat)
    mean=statpred.mean(-1,True)
    flat=const.mean(-1,True)
    out=torch.stack((basic+flat,act+flat,statpred,const,now+flat,memory+flat,
                     flat.expand_as(act),mean.expand_as(act)), -2)
    total=(v1*scale)@b.total
    within=(v1*scale)@b.var
    between=(v1*(mat-act[...,None,:]).square().mean(-1)).sum(-1)
    static=(w*sc/(len(b.a)-2))@dc
    den=total.clamp_min(EPS)
    weight=(v1*(b.rad.log())).sum(-1)
    spread=(v1*(b.rad.log()-weight[...,None]).square()).sum(-1).sqrt()
    echo=(v1*(b.sigma.log())).sum(-1)
    compatibility=(past.softmax(-1).sqrt()*v1.sqrt()).sum(-1)
    feat=torch.stack((weight,spread,echo/12.,compatibility,phase.squeeze(-1),
            ratio.log().clamp(-6.,6.),(q.mean(-1)/contrast.squeeze(-1)).asinh(),
            (within/den).sqrt(),(between/den).sqrt(),(static.clamp_min(0)/den).sqrt().asinh(),
            (rms(act)/den.sqrt()).asinh(),(rms(ctr(statpred)-act)/den.sqrt()).asinh()),-1)
    return out,feat,(v1,scale,total,within,between)


def summarize(g,h):
    # Fit on three whole corners and test on the fourth. No response from
    # the held-out corner is used in its fit or in its pilot evidence.
    x,y=l.gather(h,g)
    hist=torch.stack([torch.stack(infer(g,j,x[:,:,j],None),2)for j in range(3)],2)
    scores=hist.mean(2).unflatten(1,(4,5)).mean(2)
    leave=(scores.sum(1,True)-scores)/3.
    hold=leave.repeat_interleave(5,dim=1).unbind(2)
    present=scores.mean(1,True).unbind(2)
    out=[]
    for j in range(3):
        val,d,w=infer(g,j,x[:,:,j],hold)
        out.append(val)
    val=torch.stack(out,2)
    tc=ctr(y)[:,:,None,None]
    vc=ctr(val)
    z=rms(tc).sum(1).clamp_min(EPS)
    full=rms(y).sum(1).clamp_min(EPS)[:,None,None]
    score=rms(tc-vc).sum(1)/z
    gap=rms(y[:,:,None,None]-val).sum(1)/full
    amp=rms(vc).sum(1)/z
    projected=(tc*vc).sum((1,4))/(tc.square().sum((1,4))*vc.square().sum((1,4))).sqrt().clamp_min(EPS)
    dc_error=(y.mean(-1)[:,:,None,None]-val.mean(-1)).abs().sum(1)/full
    corner=rms(tc-vc).unflatten(1,(4,5)).sum(2)
    base=rms(tc).unflatten(1,(4,5)).sum(2).clamp_min(EPS)
    wins=(corner<base).double().mean(1)
    spread=(corner/base).clamp_max(4.).std(1,unbiased=False)
    gain=((tc*vc).sum((1,4))/vc.square().sum((1,4)).clamp_min(EPS)).clamp(-1.,1.5)
    # Recoverability is empirical on earlier, disjoint coordinates.
    replay=torch.stack((score,gap,amp,projected,dc_error,wins,spread,gain),-1)
    return present,replay


def actions(g,hist,pilot):
    prior,replay=hist
    out,feat,(w,sc,total,within,bt)=infer(g,-1,pilot,prior)
    k=[]
    for j in range(3):
        shared,known,base=op.lossrisk(g,j,s.bank(g,-1,pilot.device).features(pilot),w,sc)
        k.append(torch.stack((known,shared,base),-1))
    raw=torch.stack(k,2)
    known,shared,base=raw.unbind(-1)
    scale=base.clamp_min(EPS)
    low=(known/scale).clamp_min(0.).sqrt()
    high=(shared/scale).clamp_min(0.).sqrt()
    q=replay[...,0]
    risk=q[...,:6].mean(-1)
    weighted=.5*q[...,0]+.25*q[...,1]+.25*q[...,2]
    r=weighted[:,None].expand_as(low)
    # Leave-corner-out performance of actual extrapolators, bounded
    # optimism with respect to the pilot mixture.
    combo=r.clamp(.05,2.)*.78+.22*low
    return torch.stack((combo,r,low,high,.5*(low+high)), -1),feat,raw


def features(g,hist,j,v):
    prior,replay=hist
    raw,f,(w,sc,total,within,bt)=infer(g,j,v,prior)
    return raw,f
