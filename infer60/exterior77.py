"""Counterfactual continuation on earlier, fully external address blocks."""
import torch
from . import wave77 as m,operator75 as op,shell75 as s,adapt74 as base,layout74 as l
EPS=m.EPS
ctr,rms=m.ctr,m.rms
MODELS=("DriftFit","DriftLevel","NoShift","Isotropic","NoRecord77","H53","AKR","Average","Recover","Broad","Memory","Measured","Zero")
K=len(MODELS)


def prototypes(g,j,v,hist,net,past,raw):
    primary=m.fields(g,j,v,hist)
    # 'past' is a per-window leave-corner-out score. The H75 aggregate
    # helper averages over all windows, so evaluate its weights explicitly.
    law=s.bank(g,j,v.device)
    a=law.features(v)
    ll=law.evidence(a)[0]
    pred=law.response(a)
    mid=(v[...,law.a].double()+v[...,law.b].double())*.5@law.d
    old=s.bank(g,-1,v.device)
    delay=old.evidence((v[...,9:18].double()-v[...,:9].double())@old.d)[0]
    p0=op.contract(law,ll.flatten(0,1)[:,None],past.expand_as(ll).reshape(-1,1,len(s.LAWS)),
                law.evidence(mid)[0].flatten(0,1)[:,None],delay.flatten(0,1)[:,None])
    p={k:(p0[k].reshape_as(ll)[...,None]*pred).sum(-2)for k in ("Average","Adaptive","Broad","Memory")}
    q=base.h53(net,v,g,j)
    u=base.akr(v,g,j)
    st=m.b.infer(g,j,v,raw)[0][...,2,:]
    z=st.mean(-1,True)
    a=[p[k]+z for k in ("Average","Adaptive","Broad","Memory")]
    return torch.cat((primary,torch.stack((q,u,*a,st,torch.zeros_like(q)),-2)),-2)


def setup(g,h,net):
    x,y,hist,hold=m.memory(g,h)
    ev=[]
    for j in range(3):
        ev.append(torch.stack(m.b.infer(g,j,x[:,:,j],None),2))
    z=torch.stack(ev,2).mean(2).unflatten(1,(4,5)).mean(2)
    without=((z.sum(1,True)-z)/3.).repeat_interleave(5,dim=1)
    prototype=[]
    for j in range(3):
        prototype.append(prototypes(g,j,x[:,:,j],hold,net,without[:,:,0],without.unbind(2)))
    yhat=torch.stack(prototype,2)
    return x,y,hist,z,yhat


def metrics(archive):
    x,y,hist,z,yhat=archive
    eps=EPS
    t=y[:,:,None,None]
    def rate(truth,prediction):
        return rms(truth-prediction).sum(1)/rms(truth).sum(1).clamp_min(eps)
    center=rate(ctr(t),ctr(yhat))
    full=rate(t,yhat)
    c=(ctr(t)*ctr(yhat)).mean(-1).sum(1)
    power=ctr(yhat).square().mean(-1).sum(1)
    q=ctr(t).square().mean(-1).sum(1)
    gain=(c/(power+.01*q).clamp_min(EPS)).clamp(-.25,1.25)
    return center,full,gain


def history(g,h,net):
    x,y,hist,z,p=setup(g,h,net)
    return hist,z,metrics((x,y,hist,z,p))


def current(g,j,v,net,book):
    hist,z,stats=book
    r=z.mean(1,True)
    return prototypes(g,j,v,hist,net,r[:,:,0],r.unbind(2))


def decision(g,pilot,book):
    hist,z,(scores,full,gain)=book
    rp=m.pilotrisk(g,pilot,hist)
    err=scores[...,[0,1,5,6,8,11]].clamp(0.,2.)
    observed=err.mean(-1)[:,None].expand_as(rp[...,0])
    prior=rp.mean(-1)
    # Compare stationary relative change with past quality on the
    # same aperture. All computation precedes reading the paid values.
    scale=(err.amin(-1)+.03).reciprocal()
    harmonic=(1./(err+.03)).mean(-1).reciprocal()[:,None].expand_as(prior)
    return torch.stack((.65*observed+.35*prior,observed,rp[...,0],rp[...,1],harmonic),-1)


def response(j,candidate,book):
    hist,z,(scores,full,gain)=book
    v=scores[:,None,j]
    a=full[:,None,j]
    ell=-(v+.06).log()
    scaled=ctr(candidate)*gain[:,None,j,:,None]
    contrast=ctr(candidate)
    dc=candidate.mean(-1)
    def weighted(t,sharp,correct=False):
        wt=(ell*sharp).softmax(-1)
        mean=(dc*(-(a+.05).log()*sharp).softmax(-1)).sum(-1,True)
        return (t*wt[...,None]).sum(-2)+mean
    return torch.cat((torch.stack((weighted(contrast,11.),weighted(contrast,40.),
                    weighted(scaled,10.),weighted(.7*contrast+.3*scaled,25.)),-2),candidate),-2)
