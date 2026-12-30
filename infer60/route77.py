"""Cross-fit a local predictor and a packet risk, on disjoint exterior corners."""
import torch
from . import exterior77 as e,wave77 as w
from .exterior77 import ctr,rms,EPS

METHODS=("Route","Align77","Hold77","Smooth77","Clipped77","Sparse77")
POLICIES=("Control77","Local77","Proxy77","Known77","Offset77","Even77","Pair77")
# One share per expert family. Avoid assigning four times the mass to
# the four variations of any one model. All means below use the full
# (not centered) replay objective for selecting predictions.
FAMILIES=((0,1,4),(5,),(6,),(7,8,9,10,11),(12,))


def gates(err,sharp):
    logits=-(err+.05).log()*sharp
    prior=logits.new_tensor([1/len(next(v for v in FAMILIES if k in v))if k not in (2,3)else 0.
                             for k in range(e.K)])
    return (logits+prior.log()).softmax(-1)


def stats(x,y,hist,z,yhat):
    scores,full,gain=e.metrics((x,y,hist,z,yhat))
    # Cross-score mixture weights, leaving out each block's outcomes.
    # Feature priors for the other blocks may include this block's
    # exterior covariates. This is a proxy, not an independent test.
    t=y[:,:,None,None]
    loss=rms(ctr(t)-ctr(yhat)).unflatten(1,(4,5)).sum(2)
    denom=rms(ctr(t)).unflatten(1,(4,5)).sum(2)
    out=(loss.sum(1,True)-loss)/(denom.sum(1,True)-denom).clamp_min(EPS)
    weight=gates(out,40.).repeat_interleave(5,dim=1)
    pred=(weight[...,None]*ctr(yhat)).sum(-2)
    residual=rms(pred-ctr(y[:,:,None])).unflatten(1,(4,5)).sum(2)
    risk=residual.sum(1)/denom.sum(1).squeeze(-1).clamp_min(EPS)
    return scores,full,gain,risk


def history(g,h,net):
    x,y,hist,z,p=e.setup(g,h,net)
    return hist,z,stats(x,y,hist,z,p)


def expert(book):
    hist,z,(c,a,g,r)=book
    return hist,z,(c,a,g)


def decision(g,pilot,book):
    hist,z,(score,full,gain,risk)=book
    pair,proxy,known,offset,inv=e.decision(g,pilot,expert(book)).unbind(-1)
    prior=(known+offset)*.5
    # Between-layout differences in posterior risk are applied as
    # control variates. One observation-dependent share per query.
    price=risk[:,None].clamp(0.,2.)
    change=prior-prior.mean(-1,True)
    local=price+.50*change
    control=.5*(price+proxy)+.60*change
    return torch.stack((control,local,proxy,known,offset,inv,pair),-1)


def response(j,candidate,book):
    hist,z,(score,full,gain,risk)=book
    v=score[:,None,j]
    a=full[:,None,j]
    dc=(candidate.mean(-1)*gates(a,40.)).sum(-1,True)
    c=ctr(candidate)
    mass=gates(v,40.)
    out=(mass[...,None]*c).sum(-2)
    damp=gain[:,None,j,:,None].clamp(.0,1.)
    soft=(gates(v,15.)[...,None]*c).sum(-2)
    mod=(mass[...,None]*(c*damp)).sum(-2)
    # Conservative selective shrinkage. For weak improvements over
    # predicting zero, discount only the contrast, never the mean.
    trust=(1.-risk[:,None,j,None]).clamp(0.,.08)/.08
    cur=c[...,4,:]
    spec=c[...,8,:]
    choice=mass[...,:5].sum(-1,True)
    align=out*.50+.50*(choice*cur+(1.-choice)*spec)
    route=out*(.82+.18*trust)
    selected=torch.stack((route,align,out,soft,mod,trust*out),-2)+dc[...,None]
    return torch.cat((selected,e.response(j,candidate,expert(book)),),-2)


def current(g,j,v,net,book):
    return e.current(g,j,v,net,expert(book))
