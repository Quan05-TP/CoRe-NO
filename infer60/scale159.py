"""Low- and high-frequency law comparison using held-out exterior changes.
The only current packet available at inference has shape (...,75).
"""
import numpy as np,torch
from . import law157 as m
from .design80 import rms,ctr,dot

GRIDS=((6,1.e-7),(9,2.e-4),(14,3.e-5),(18,.002))
DETAILS=("train","held","now","mass","lag","ambiguity","support","use","speed","extrapolate","size","valid")
NAMES=("Adaptive","Spatial","Posterior","Conditional","Skeptic","HistoryOnly","NowOnly",
       "NoPosterior","NoPrior","NoSpeed","Static","NoLag","Reverse","Full","Half","Forced","Noise","NoMotion",
       "Singular","LocalOnly","ParamOnly","SpatialOnly","Blocked","Simple","Single","Scale6","Scale9","Scale14","Scale18")


def grid(h,q,g,radius,reg,period=128):
    v=m.build(g,period,radius,h.device)
    d=m.advance(h,g)
    packet=m.packet(q,g)
    first=m.train(d,v,4,reg,8)
    full=m.train(d,v,5,reg,3,first["rate"])
    pred,t=m.forecast(d,packet,v,full,first)
    # Check that time was identified on the primary 33 sensors, then predict
    # the nine previous increments without fitting their query samples.
    phi=full["z"]
    offset=(full["amp"]*full["offset"][:,:,0]).sum(-1)
    phase=torch.exp(phi[:,:,None]*torch.arange(25,109,device=q.device,dtype=torch.double)[:,None])
    transform=v[2][None,None,:42]*full["weight"][:,None,None]*torch.exp(phi[:,:,None]*v[3][:42,None])
    amplitude=torch.complex(*full["amp"].chunk(2,-1))
    now=((amplitude[:,:,None]*phase)@transform.transpose(-2,-1)).real-offset[:,:,None,None]
    now=now*full["unit"][:,None,None,None]+full["mean"][:,None,:,None]
    e=now[:,None]-packet[:,:,None,None]
    best=rms(e[...,:33]).argmin(-1,True)
    check=rms(e[...,33:]).gather(-1,best).squeeze(-1)
    scale=(rms(packet[...,:33])+.15*rms(packet[...,33:])).clamp_min(1.e-25)
    lag=check/scale[...,None]
    # A zero-change exterior packet cannot identify an amplitude.
    return pred,torch.cat([t,lag[...,None]],-1)


def generate(h,q,g,cut=GRIDS,period=128):
    out=[]
    for r,reg in cut:
        records=[]
        block=4 if r<14 else 2 if r==14 else 1
        for a,b in zip(h.split(block),q.split(block)):
            records.append(grid(a,b,g,r,reg,period))
        out.append(tuple(map(torch.cat,zip(*records))))
    return tuple(map(lambda seq:torch.stack(seq,2),zip(*out)))


def gate(x,b):
    return 1./(1.+(x/b).pow(4))


def combine(pred,t,spatial,secondary,g):
    assert t.shape[2:]==(4,6,17)
    n,q=t.shape[:2]
    value=pred.flatten(2,3)
    stat=t.flatten(2,3)
    fit,held,now,_,peak,ratio,cond,err,delay,u,v,dec,scale,size,_,_,lag=stat.unbind(-1)
    # Cap influences but never let worsening diagnostics earn trust.
    tr=(.18*(fit+.0002).log()+.24*(held+.0003).log())
    co=(.42*(now+.0004).log()+.16*(lag+.003).log())
    cost=tr+co+.07*torch.log1p(err.clamp_max(100.))+.22*(ratio-2.5).clamp(0.,3.)
    wt=(-6.*cost).softmax(-1)
    pt=(wt[...,None]*stat).sum(2)
    fit0,held0,now0,_,peak0,ratio0,cond0,err0,delay0,u0,v0,_,scale0,size0,_,_,lag0=pt.unbind(-1)
    y=(value*wt[...,None,None]).sum(2)
    first=y[:,:,0]
    pure=y[:,:,4]
    disagreement=(rms(value[:,:,:,0]-first[:,:,None])*wt).sum(2)/(
            .08*size0+rms(first)).clamp_min(1.e-25)
    conf=gate(held0,.33)*gate(now0,.45)*gate(fit0,.25)
    valid=gate(lag0,.45)
    trust=conf*valid*gate(disagreement,.58)
    def mix(w,forecast=first,ref=spatial):return ref+w[...,None]*(forecast-ref)
    # Stop trusting an apparently precise posterior when the observed law
    # has failed in a future time window, at the packet or on the pilots.
    novelty=(1.-gate((now0+.1*lag0)/(.012+held0),6.))
    movement=trust*(1.-.85*novelty)
    wr=1./(1.+(held0/.28).square()+(now0/.32).square()+(lag0/.4).square())
    hs=gate(held0,.25)
    ns=gate(now0,.33)
    def by(cost,idx=0):
        return ((-6.*cost).softmax(-1)[...,None]*value[:,:,:,idx]).sum(2)
    family=torch.arange(24,device=t.device)%6
    static=by(cost.masked_fill((family!=2)&(family!=3),torch.inf))
    signal=gate(err0,.38)
    top=cost.argmin(-1)
    best=m.select(value[:,:,:,0],top)
    # Identical candidate computations also produce the spatial-only and
    # fixed-order controls. Interventions below are made after fitting.
    items=[mix(movement),spatial,mix(trust,pure),mix(trust),mix(wr),mix(hs,by(tr)),mix(ns,by(co)),
           mix(movement,y[:,:,2]),mix(movement,y[:,:,1]),mix(movement,static),static,
           mix(conf,y[:,:,5]),mix(movement,y[:,:,6]),mix(conf),mix(movement*.5),first,
           mix(trust*signal),mix(trust,secondary),mix(.6*movement,first,secondary),
           secondary,mix(movement,by(tr+co)),mix(movement,y[:,:,1],secondary),mix(conf*valid),
           mix(hs*ns),mix(movement,best)]
    for k in range(len(GRIDS)):
        w=t[:,:,k,:,15]
        f0=(w[...,None,None]*pred[:,:,k]).sum(2)[:,:,0]
        s0=(w[...,None]*t[:,:,k]).sum(2)
        items.append(mix(gate(s0[...,1],.33)*gate(s0[...,2],.4),f0))
    out=ctr(torch.stack(items,2))
    a=torch.stack((fit0,held0,now0,wt.amax(-1),lag0,disagreement,conf,movement,
                  (u0*u0+v0*v0).sqrt(),rms(first-spatial),ratio0,valid),-1)
    assert out.shape==(n,q,len(NAMES),16)and out.isfinite().all()and a.isfinite().all()
    return out,a
