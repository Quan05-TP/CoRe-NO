"""Estimate which *correction* is recoverable from one exterior experiment.

The packet is never compared with a different contemporary packet. Features
are dimensionless. A label is used only by the separate source learner.
"""
import torch
from . import isolate121 as m
from .design80 import rms,ctr,logratio,unit

EPS=1.e-30
METHODS=("H53","Trace","Kriging","TraceJ0","Pure","Round","Adaptive","Kernel",
         "Smooth","Euclid","Median","Front","Scale","Proxy","State","Reader","Zero")
N=len(METHODS)
LOCS=METHODS[:-4]
K=len(LOCS)
BANDS=3


def agreement(x,y):
    # Zero-norm vectors carry no signed information.
    return m.dot(unit(x),unit(y)).clamp(-1.,1.)


def distance(x,y):return rms(x-y)


def split(u,P):return torch.einsum("...ki,bid->...bkd",u,P)


def norms(u):return torch.log1p(4.*u.clamp(0.,1.e4))


def evidence(x,g,linear,front,spec,kernel,diag,prior,cache,law=0):
    z,scale,ctx,meta,truth,raw=x
    size=scale[:,20:]
    ones=torch.ones_like(size)
    P=cache["mask"]
    basic=[linear[:,:,m.c.BASIC.index(k)].double()for k in ("Trace","Kriging","TraceJ0")]
    static=torch.cat((prior[:,:,None],torch.stack(basic,2),z[:,:,0,[0,1,4]]*scale[...,None,None],
                    kernel[:,:,[0,2,3,11]],front[:,:,[0]],spec[:,:,[0]]),2)
    assert static.size(2)==K
    bounded=m.b.cast(static,scale[...,None],1.65)/scale[...,None,None]
    history=bounded[:,:20]
    current=bounded[:,20:]
    target=truth
    # Same four physical locations in every outer training split.
    # Use log agreement, risk, transfer dispersion and norm calibration.
    w=scale[:,:20]
    w=w/(w.mean(1,True)+.07*w+EPS)
    out=rms(target)
    mass=w*out
    sim,trust,jump,ext=m.r.weights(ctx)
    share=sim*w[:,None,:]
    local=share/(share.sum(-1,True)+EPS)
    global0=w/(w.sum(1,True)+EPS)
    err=distance(history,target[:,:,None])
    risk=(err*w[...,None]).sum(1)/(mass.sum(-1,True)+EPS)
    blocks=(err*w[...,None]).unflatten(1,(4,5)).sum(2)
    block_denom=mass.unflatten(1,(4,5)).sum(2)
    block_loss=blocks/(block_denom[...,None]+.008*mass.sum(1)[:,None,None]+EPS)
    local_loss=(local@err)/(local@out[...,None]+EPS)
    hist_fit=agreement(history,target[:,:,None])
    local_cos=local@hist_fit
    hcos=(hist_fit*global0[...,None]).sum(1)
    ratio=((rms(history)*w[...,None]).sum(1)/(mass.sum(-1,True)+EPS))
    pastband=split(history,P)
    hidden=split(target[:,:,None],P)
    b_loss=(rms(pastband-hidden)*w[...,None,None]).sum(1)/(rms(hidden)*w[...,None,None]).sum(1).clamp_min(EPS)
    b_cos=(agreement(pastband,hidden)*global0[...,None,None]).sum(1)
    b_mag=(rms(pastband)*w[...,None,None]).sum(1)/(rms(hidden)*w[...,None,None]).sum(1).clamp_min(EPS)
    baseline,trace=m.bases(x,g,linear,front,spec,kernel,diag,prior)
    common=baseline[:,:,0]/size[...,None]
    statefield=cache["view"]["values"][:,:,law]
    state=m.b.cast(statefield,size,1.65)/size[...,None]
    body=ctr(torch.cat((current,common[:,:,None],state[:,:,None]),2))
    fields=split(body,P)
    ref=split(common[:,:,None],P)
    assert fields.shape[-3:]==(BANDS,N-2,16)
    patterns=ctx[:,20:,:11].clamp(-7.,7.)
    hist=ctx[:,:20,:11].mean(1,True)
    drift=logratio(size,scale[:,:20].mean(1,True))
    hsig=logratio(rms(scale[:,:20]),scale[:,:20].mean(1))[:,None]
    details=diag[:,20:]
    # State diagnostics carry the model discrepancy tests, not an oracle
    # characterization of fit or of packet age.
    u=cache["u"]
    state_features=torch.stack((norms(u[...,0]*270.),norms(u[...,1]*2.),norms(u[...,2]*65.),
       u[...,3],norms(u[...,4]),norms(u[...,6]),norms(u[...,14]),cache["view"]["w"],
       cache["gate"],cache["mass"],cache["count"]/6.,norms(rms(statefield)/size)), -1)
    common_features=torch.stack(torch.broadcast_tensors(
        ones*(g/14.),trust,jump,ext,drift,hsig,trace[...,0],trace[...,4],trace[...,5],
        details[...,0],details[...,1],details[...,2],details[...,3],details[...,5],details[...,6],
        details[...,7],details[...,8],details[...,12],details[...,13],details[...,15],
        norms(risk.amin(1)[:,None]),norms(block_loss.amin(-1).mean(-1,True)),
        norms((rms(target)*w).sum(1,True)/(w.sum(1,True)+EPS))),-1)
    cond=torch.cat((common_features,patterns,patterns-hist),-1)
    h=fields.new_zeros((*fields.shape[:-1],9))
    h[...,:K,:]=torch.stack(torch.broadcast_tensors(
        norms(risk[:,None,None]),norms(block_loss.std(1)[:,None,None]),norms(local_loss[:,:,None]),
        hcos[:,None,None],local_cos[:,:,None],norms(ratio[:,None,None]),
        norms(b_loss[:,None]),b_cos[:,None],norms(b_mag[:,None])),-1)
    metrics=torch.stack((norms(rms(fields)),agreement(fields,ref),norms(distance(fields,ref)),
                     agreement(fields,fields[...,:1,:]),agreement(fields,fields[...,7:8,:]),
                     norms(rms(body))[:,:,None].expand_as(h[...,0]),
                     agreement(body,common[:,:,None])[:,:,None].expand_as(h[...,0])),-1)
    expert=torch.cat((h,metrics),-1)
    bands=torch.stack((norms(rms(ref[...,0,:])),norms(rms(fields[:,:,:,:K].mean(-2))),
       norms(rms(fields[:,:,:,:K]-ref).mean(-1)),norms(b_loss.amin(-1)[:,None].expand_as(ref[...,0,0]))),-1)
    record=dict(fields=fields,cond=cond,band=bands,expert=expert,checks=state_features,scale=size)
    for k,item in record.items():
        assert item.isfinite().all(),k
    return record


def join(data,reader):
    """Add one alternative readout, never votes of several neural fits."""
    a=data["fields"]
    common=a[...,-2,:]
    y=m.b.cast(reader.double(),data["scale"].double(),1.65)/data["scale"].double()[...,None]
    p=split(y[:,:,None],m.modes.masks(a.device)).to(a.dtype)
    zero=0.*p
    fields=torch.cat((a,p,zero),-2)
    phi=torch.stack((norms(rms(p[...,0,:])),agreement(p[...,0,:],common),
        norms(distance(p[...,0,:],common)),agreement(p[...,0,:],a[...,0,:]),
        agreement(p[...,0,:],a[...,7,:]),norms(rms(y)).to(a.dtype)[:,:,None].expand_as(common[...,0]),
        agreement(y,common.sum(-2)).to(a.dtype)[:,:,None].expand_as(common[...,0])),-1)
    expert=data["expert"]
    more=torch.zeros_like(expert[...,:2,:])
    more[...,0,9:]=phi
    more[...,1,11]=norms(rms(common))
    expert=torch.cat((expert,more),-2)
    assert fields.shape[-3:]==(BANDS,N,16) and expert.shape[-2:]==(N,16)
    return fields,expert
