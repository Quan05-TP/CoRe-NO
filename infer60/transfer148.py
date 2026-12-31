"""Matched deployment challenge. Reconstruct every held-out outer center.

Remove a whole physical corner from the 4,060-input history and substitute
the diagonally opposite corner to preserve the fixed model input length.
No part of a reconstructed center re-enters that network's support.
"""
from functools import lru_cache
import numpy as np,torch
from . import batch141 as b,read146 as read,lens142 as lens
from .design80 import ctr,rms
from .registry import ar,save,table

EXT=("Anchor","Trans","Limited","Middle","NoShift","Current","Free","Calibrated",
     "Site","Prior","Half","Strict","Signed","Solo","Nearest")
NATIVE=read.READERS+read.PROBE+b.ALTS
RECORDS=("control","deployed","scale","disturbance","margin","exposed","step",
         "history_error","kernel_error","transfer","bound","jump")
EPS=1.e-28


@lru_cache(None)
def assignments(g,device):
    addr,ix,iy=b.l.past(g)
    indices={tuple(s):j for j,s in enumerate(addr)}
    maps=[]
    for k,(x,y)in enumerate(b.l.SHIFTS):
        held=np.unique(np.r_[ix[k*5:k*5+5].ravel(),iy[k*5:k*5+5].ravel()])
        assert len(held)==1015
        tr=np.arange(len(addr))
        tr[held]=[indices[tuple(p)]for p in (addr[held]-[2*x,2*y,0])]
        assert not np.isin(tr,held).any()
        assert len(np.unique(tr))==3*1015
        maps.append(tr)
    return torch.as_tensor(np.stack(maps),device=device)


def reserve(h,g):
    x,y=b.l.gather(h,g)
    maps=assignments(g,h.device)
    new=h[:,maps].flatten(0,1)
    q=x[:,:,0].unflatten(1,(4,5)).flatten(0,1)
    assert new.shape==(4*len(h),4060)and q.shape==(4*len(h),5,75)
    return new,q,ctr(y)


def prepare(h,q,g,net):
    a,w,y=reserve(h,g)
    raw,scale=b.old.features.prepare(a,w,g,net)
    new,m=b.old.features.prepare(h,q,g,net)
    assert raw.shape==(4*len(h),5,new.size(-1))
    return torch.cat((raw.unflatten(0,(len(h),4)).flatten(1,2),new),1),torch.cat(
           (scale.unflatten(0,(len(h),4)).flatten(1,2),m),1),y


def check_inputs(h,g):
    z,query,target=reserve(h,g)
    bad=h.clone()
    bad[:,b.l.past(g)[2][:5].flatten()]+=1.
    again,measured,_=reserve(bad,g)
    assert torch.equal(z[::4],again[::4])
    assert torch.equal(query,measured)
    return True


def inner(a,b):return (a*b).mean(-1)


def cross(x,now):
    # For each pseudo target mix estimates available outside its location.
    # The strict forecast supplies a second fold of scores for these weights.
    k=x.size(2)
    mask=torch.arange(k,device=x.device)==0
    power=40.
    weight=(-(x-.045*mask.double())*power).softmax(-1)
    return (weight[...,None]*now).sum(2)


def combine(h,q,g,prior,traces,bank,proposal,nested=None):
    v=lens.candidates(prior,traces,bank)
    x,y=b.l.gather(h,g)
    y=ctr(y)
    observations=torch.cat((x[:,:,0],q),1)
    _,ctx,e=lens.z.extract(observations,g)
    scale=(e+.07*rms(prior)).clamp_min(EPS)
    target=y/scale[:,:20,None]
    dims=scale[...,None,None]
    v=v/dims
    u=proposal/dims
    mag=rms(target)
    energy=mag.sum(1,True)
    hist=v[:,:20]
    q0=v[:,20:]
    loss=rms(target[:,:,None]-hist)
    # Measured support mismatch between far and near proxy locations.
    region=(ctx[:,20:,None,:]-ctx[:,None,:20,:]).square().mean(-1).sqrt()
    shift=lens.ratio(e[:,20:],e[:,:20].mean(1,True)).abs()
    agreement=(-.4*shift-.5*region.amin(2).square()).exp()
    quality=loss.sum(1)/energy.clamp_min(EPS)
    def pool(data,strength=40.):
        return (q0*(-strength*data).softmax(-1)[...,None]).sum(2)
    adjusted=quality[:,None,:]+0.*shift[...,None]
    adjusted=adjusted.clone()
    adjusted[...,0]-=.025+.065*(1.-agreement)
    anchor=pool(adjusted)
    # All decision features below are obtained without a query target.
    loc=loss.unflatten(1,(4,5)).sum(2)
    mass=mag.unflatten(1,(4,5)).sum(2)
    if nested is not None:
        omit=nested
    else:
        omit=(loss.sum(1,True)-loc).clamp_min(0.)/(energy-mass).clamp_min(EPS)[...,None]
    proxy=cross(omit.repeat_interleave(5,1),hist)
    z=u[:,:20]
    err=rms(z-target[:,:,None])
    c_err=rms(proxy-target)
    baseline=c_err.sum(1,True)/energy.clamp_min(EPS)
    risk=err.sum(1)/energy.clamp_min(EPS)
    offset=proxy[:,:,None]
    deltas=z-offset
    base=target[:,:,None]-offset
    advantage=rms(base)-err
    first=-lens.gradient(-base,deltas)
    def block(z):
        t=z.unflatten(1,(4,5)).sum(2)
        return t/(mass[...,None]+.02*energy[...,None]+EPS)
    gain=block(advantage)
    slope=block(first)
    spread=gain.std(1,unbiased=False)
    ref=anchor[:,:,None]
    current=u[:,20:]
    change=current-ref
    step=rms(change)
    # Construct a transferable direction on the line between the fixed
    # spatial estimate and any one trained reader. No other neural
    # candidate enters the direction or its weights.
    avg=gain.mean(1)
    signed=slope.mean(1)
    floor=avg-.33*spread
    trust=agreement[...,None]
    jump=step/(.03+rms(deltas).mean(1)[:,None])
    switch=(floor[:,None]-.022*(1.-trust)-.024*(jump-1.).clamp_min(0.))
    probability=((switch-.014)/.028).sigmoid()
    gate=(.65+.35*trust)*probability
    # Exact per-ray bounded secants. The external anchor is fixed
    # throughout the historical window. Use the same seven knots as H143.
    seq=(0.,.1,.25,.45,.7,1.,1.25)
    values=torch.stack([block(rms(base)-rms(base-z0*deltas))for z0 in seq],-1)
    limits=values.mean(1)-.33*values.std(1,unbiased=False)
    costs=limits[:,None]-(.022*(1.-trust)+.024*(jump-1.).clamp_min(0.))[...,None]*z.new_tensor(seq)
    support,index=costs.max(-1)
    amt=z.new_tensor(seq)[index]
    certainty=support.clamp_min(0.)/(support.abs()+.009)
    label=amt*certainty
    direction=change*label[...,None]
    shifted=(rms(deltas).mean(1)[:,None]+.03)*1.8
    limited=shifted/step.clamp_min(EPS)
    temporal=ref+gate[...,None]*change
    prediction=ref+direction
    hard=ref+direction*limited.clamp_max(1.)[...,None]
    neutral=ref+((avg[:,None]-.005)/.025).sigmoid()[...,None]*change
    near=(-region).softmax(-1)
    local=(near@advantage)/((near@mag[...,None])+.002)
    ref0=ref.expand_as(current)
    def lerp(w):return ref+w[...,None]*change
    pos=(signed/(signed.abs()+.028)).clamp_min(0.)
    mixed=torch.stack((ref0,prediction,hard,temporal,neutral,current,
          lerp(amt),lerp(amt*trust),lerp((gain.amin(1)>0.)[:,None].double()),
          q0[:,:,:1].expand_as(current),lerp(gate*0.+.5),lerp((support>.025).double()*amt),
          lerp(pos[:,None]),lerp((risk<baseline)[:,None].double()),lerp((local/.07).sigmoid())),3)
    stats=torch.stack(torch.broadcast_tensors(agreement[...,None],label,scale[:,20:,None],spread[:,None],
           avg[:,None],signed[:,None],step,risk[:,None],baseline[:,None],support,switch,jump),-1)
    assert mixed.shape[3:]==(len(EXT),16)and stats.size(-1)==len(RECORDS)
    assert mixed.isfinite().all()and stats.isfinite().all()
    return ctr(mixed)*scale[:,20:,None,None,None],stats


def strict_bank(h,g):
    # For outer fold j, replace all 1,015 of its readings before
    # recomputing statistics for the other three validation locations.
    # Discard predictions for the duplicated group AND its donor. Retaining
    # two disjoint address blocks keeps the duplicated block from
    # contributing directly to an inner validation label.
    held,_,_=reserve(h,g)
    # All posterior support at historical locations excludes their own
    # corner. Use a real single instrument for the required unused query.
    filler=b.l.gather(held,g)[0][:,:1,0]
    k=b.kr.packet(held,filler,g)[0].double()[:,:20]
    return ctr(k.unflatten(0,(len(h),4)))


def evidence(h,g,prior,traces,nested):
    x,y=b.l.gather(h,g)
    _,_,e=lens.z.extract(x[:,:,0],g)
    scale=(e+.07*rms(prior[:,:20])).clamp_min(EPS)
    target=ctr(y)/scale[...,None]
    z=prior[:,None,:20].expand(-1,4,-1,-1)
    v=traces[:,None,:20].expand(-1,4,-1,-1,-1)
    scores=lens.candidates(z.flatten(0,1),v.flatten(0,1),nested.flatten(0,1))
    scores=scores.unflatten(0,(len(h),4))/scale[:,None,:,None,None]
    err=rms(target[:,None,:,None]-scores)
    eye=torch.arange(4,device=x.device)
    block=eye.repeat_interleave(5)
    # Only the other two corners are scored in the nested fit.
    use=((block[None]!=eye[:,None])&(block[None]!=3-eye[:,None])).double()
    mass=use@rms(target).unsqueeze(-1)
    return (err*use[None,:,:,None]).sum(2)/mass.clamp_min(EPS)
