"""Transfer within a family of external experiments.

One map is used with every history, without the identity of a system,
its boundary, the elapsed time, or an answer on a target domain. All
proxy outcomes used for weighting are on the paid exterior.
"""
import torch
from . import bridge89 as b,controls85 as c,rule84 as r,reconcile98 as rec
from .design80 import ctr,rms
from .bridge89 import blend
EPS=1.e-60
SPATIAL=("Local","NoDirection","NoKernel","NoChart","Proxy","Krig","History",
         "Convex","Covariance","Unscaled","Stationary","HistoryOnly","NeuralOnly",
         "Shift","ProxyKernel","PureKernel","Null")
INFO=("kernel","chart","spatial","ordinary","ext_error","kept","external","shock",
      "shift","alternate","risk","history","broad","level")


def metric(z,truth):
    return rms(ctr(z)-truth).sum(1,True)/rms(truth).sum(1,True).clamp_min(1.e-30)


def bounded(z,scale):
    return b.cast(z,scale,1.4)


def spatial(x,g,linear,raw,ds,historic,nonpar,kn,chart):
    z,unit,ctx,meta,prev,raw0=x
    sc=unit[:,20:]
    y=prev*unit[:,:20,None]
    hist=raw[:,:,6]
    instant=raw[:,:,5]
    model=nonpar[:,:,0]
    smooth=model[:,20:]
    direct=bounded(chart[:,20:],sc)
    broad=historic[:,:,r.ARM.index("Broad")]
    trust,risk,past,jump=map(lambda i:ds[...,i],(2,4,8,16))
    rough=ctx[:,20:,9]
    shock=ctx[:,20:,6]
    near=float(g==4)
    evidence=kn[:,20:,7]
    krig=bounded(linear[:,:,c.BASIC.index("Kriging")].double(),unit)
    kr=krig[:,20:]
    akr=z[:,20:,0,4]*sc[...,None]
    gp=metric(model[:,:20],y).clamp_max(4.)
    ordinary=metric(krig[:,:20],y).clamp_max(4.)
    # Smooth conditional covariance is preferable if exterior motion
    # generalizes between corners or if the current shift is substantial.
    clip=lambda x:x.clamp(0.,1.)
    cont=clip((evidence-.85)/.135)*clip((.165-risk)/.12)
    similar=clip((risk-gp+.035)/.13)*clip((evidence-.37)/.32)
    burst=clip((jump.abs()-1.0)/1.5)
    confidence=(1.-trust)*clip((evidence-.28)/.32)
    k=clip(.80*cont+.67*similar+.45*near*burst*confidence)
    # When no transferred spatial correction is supported, a smooth
    # interpolant is a low-amplitude prior. A large shift in the exterior
    # covariates instead favors the current chart.
    problem=clip((risk-.84)/.13)*clip((past-.89)/.13)
    ordinary_weight=clip(1.15*trust*problem)*(1.-.70*clip((rough+.25)/.36))
    local=blend(.56*kr+.44*akr,smooth,trust*0.+.12+near*.27)
    a=clip((past-.86)/.23)*clip((shock-1.43)/.68)*clip((rough+.66)/.55)
    quiet=clip(.78*a*(1.-.77*near)+clip((risk-.98)/.05)*clip((rough+.29)/.46)*.50)
    gate=clip((risk-.42)/.26)
    w=clip((1.-trust)*gate*clip((risk-past+.30)/.33)+.42*burst*(1.-trust))
    def merge(main,front,weights=k):
        v=blend(main,front,w)
        v=blend(v,local,ordinary_weight)
        v=blend(v,smooth,weights)
        return v*(1.-quiet)[...,None]
    current=merge(raw[:,:,0],instant)
    controlled=merge(raw[:,:,1],direct)
    nodict=merge(raw[:,:,0],instant,0.*k)
    nolearn=merge(hist,local)
    # A locally calibrated convex aggregate uses the same spatial fits.
    evals=torch.stack(torch.broadcast_tensors(risk,past,gp,ordinary),-1)
    weight=(-9.*(evals+.08).log()).softmax(-1)
    blend0=(weight[...,None]*torch.stack((hist,direct,smooth,kr),2)).sum(2)
    simple=blend(broad,local,problem)
    proxy=blend(simple,direct,w)
    fused=blend(proxy,smooth,k)
    rawk=blend(raw[:,:,0],smooth,clip((risk-gp+.04)/.17))
    rawp=blend(hist,smooth,clip((risk-gp+.04)/.17))
    union=blend(raw[:,:,0],smooth,clip((gp+.015).reciprocal()*.04))
    ans=torch.stack((current,controlled,nodict,nolearn,fused,local,hist,
              blend0,union,blend(raw[:,:,0],local,ordinary_weight),broad,raw[:,:,1],
              direct,blend(hist,direct,w),rawk,rawp,current*0.),2)
    diag=torch.stack(torch.broadcast_tensors(k,w,ordinary_weight,ordinary,gp,1.-quiet,
                trust,shock,jump,past,risk,ds[...,14],evidence,sc),-1)
    assert ans.size(2)==len(SPATIAL) and diag.size(2)==len(INFO)
    assert ans.isfinite().all() and diag.isfinite().all()
    return ctr(ans),diag
