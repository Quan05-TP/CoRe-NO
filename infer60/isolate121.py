"""Externally supported corrections shared by all single-reader alternatives.

The spatial layer only sees exterior blind-spot responses and matched
candidate predictions. A different information source, the fitted movie,
controls improvements over that layer. It contributes only in directions
where empirically admissible laws agree on the sign of a correction.
"""
import torch
from . import operator105 as op,reconcile98 as rec,bridge89 as b,rule84 as r
from . import controls85 as c,bands114 as modes
from .design80 import ctr,rms

EPS=1.e-30
SPACE=("Common","Equal","Soft","Delete","Nearest","OnlySpatial","NoAnchor","ForbidZero",
       "NoExternal","NoKernel","Withhold","Frozen","Simple","Conditional","Mixture",
       "Robust","Sensor","Damped","Same","Recent","Tangent","Single","Limited","Steep")
STATES=("Direction","Spatial","NoState","Earlier","Flip","NoClockFilter","NoAgreement",
        "NoBand","Strong","Filtered","Original","Scalar","Robust","Active","FullMean",
        "NoCurrent","Uniform","Plain","OneState","PacketLift","NoUncertainty","NoSupport")
CHECKS=("history","held","packet","peak","fit","concentration","energy","law_mass",
       "gain","movement","allow","width","rank","error","band_count","calibration")


def dot(x,y):return (x*y).mean(-1)


def rate(z,l=0.,h=1.):return ((z-l)/(h-l)).clamp(0.,1.)


def bases(x,g,linear,front,spec,kernel,info,prior):
    z,unit,ctx,meta,truth,raw=x
    tgt=truth*unit[:,:20,None]
    key=("Trace","Kriging","TraceJ0")
    direct=[ctr(linear[:,:,c.BASIC.index(t)].double())for t in key]
    # One fixed prior table shared by every instance.
    raw=torch.cat((prior[:,:,None],torch.stack(direct,2),z[:,:,0,:5]*unit[...,None,None],
               kernel[:,:,[0,2,3,11,14]],front[:,:,[0,3,12]],spec[:,:,[0,7]],
               torch.zeros_like(prior[:,:,None])),2)
    assert raw.size(2)==20
    bank=b.cast(raw,unit[...,None],1.55)
    parts=bank[:,:20]
    current=bank[:,20:]
    err=rms(tgt[:,:,None]-parts)
    mass=rms(tgt)
    blocks=err.unflatten(1,(4,5)).sum(2)
    overall=mass.sum(-1,True)
    support=mass.unflatten(1,(4,5)).sum(2)
    # The scale floor has negligible effect for nonconstant targets.
    floor=overall*.003+EPS
    avg=err.sum(1)/(overall+floor)
    risk=avg[:,None]
    cross=(blocks.sum(1,True)-blocks)/((overall-support)[...,None]+floor[...,None])
    score=-torch.log(risk+.044)
    weight=unit.new_tensor([1.9,.3,.5,.3,.4,.25,.12,.12,.8,.42,.15,.16,.15,.12,.34,.33,.33,.2,.2,.7])
    log=weight.log()
    sim,trust,_,_=r.weights(ctx)
    local=(sim@err)/((sim@mass[...,None])+.02*overall[...,None]+EPS)
    prior0=log+score*15.
    def combine(a):return torch.einsum("...k,...kd->...d",a.softmax(-1),current)
    pooled=combine(prior0)
    equal=combine(score*15.)
    softer=combine(log+score*5.)
    steep=combine(log+score*40.)
    w=(log-15.*(cross+.044).log()).softmax(-1)
    deleted=torch.einsum("bk,btkd->btd",w.mean(1),current)
    prox=(w.repeat_interleave(5,1)[...,None]*parts).sum(2)
    held=rms(prox-tgt).sum(1,True)/(overall+floor)
    lab=rate(held,.70,.99)
    good=rate(info[:,20:,7],.08,.92)
    quiet=rate(held,.94,1.05)
    since=unit[:,20:]/unit[:,:20].mean(1,True).clamp_min(EPS)
    same=1./(1.+(since.log()/1.85).square())
    cover=(trust*same).sqrt()
    nearest=combine(log+score*8.-7.*(local+.06).log())
    k=torch.arange(bank.size(2),device=unit.device)
    def without(bad):return combine(prior0.masked_fill(bad,-torch.inf))
    no_first=without(k==0)
    static=without(((k>=14)&(k<=18))|(k==0))
    nonzero=without(k==19)
    no_kernel=without((k>=9)&(k<=13))
    dyn=without((k>=4)&(k<=18))
    chart=current[:,:,0]
    gp=current[:,:,9]
    smooth=rate(good,.83,.99)*rate(.22-held,0.,.20)
    stable=b.blend(pooled,gp,smooth)
    mismatch=(1.-cover)*(.2+.8*lab)
    local0=b.blend(chart,gp,.82*rate(good,.15,.9))
    reasonable=b.blend(stable,local0,mismatch)
    cautious=reasonable*(1.-quiet*.66*cover)[...,None]
    high=b.blend(stable,chart,mismatch)
    mixture=b.blend(deleted,nearest,.5*cover)
    robust=b.blend(mixture,local0,mismatch)
    shrink=1.-rate(held,.95,1.)*rate(1.-good,.76,.98)*.75
    # Use the risk gradient at the combined estimate. Descent for an
    # external proxy objective is not implied to give internal descent.
    res=tgt-prox
    cost=rms(res)
    grad=(res/(cost+.03*mass+EPS)[...,None])[:,:,None,:]
    gain=dot(grad,parts-prox[:,:,None]).sum(1)/(overall+floor)
    tangent=combine(prior0+5.*gain[:,None].clamp(-1.,1.))
    single=combine((score*1.e4).clamp(-1.e6,1.e6))
    raw0=ctr(torch.stack((reasonable,equal,softer,deleted,nearest,static,no_first,nonzero,chart,
       no_kernel,dyn,gp,pooled,high,mixture,robust,stable,cautious,
       b.blend(stable,chart,1.-same),local0,tangent,single,stable*shrink[...,None],steep),2))
    assert raw0.size(2)==len(SPACE) and raw0.isfinite().all()
    return raw0,torch.stack(torch.broadcast_tensors(held,good,quiet,since,cover,mismatch,shrink),-1)

def license(z,v,L,unit,g):
    view=op.conditional(z,v,L,unit,g)
    u=view["summary"]
    tr,val,pkt,peak,amp,err,spread=(u[...,j]for j in (0,1,2,3,4,6,14))
    fit,held,now,clock,mag=(v[...,i]for i in (3,4,8,14,10))
    cost=(.23*(fit+.000005).log()+.26*(held+.0004).log()+.51*(now+.00004).log()
             -.12*clock.log()+.50*(mag-1.75).clamp(0.,4.))
    distance=cost-cost.amin(2,True)
    keep=distance<=.36
    prob=(-6.*distance).softmax(-1)
    den=keep.sum(-1)
    masses=(prob*keep).sum(-1)
    speed=rec.curve(tr/.003,4)*rec.curve(val/.47,3)*rec.curve(pkt/.012,3)
    size=rec.curve((amp-1.7).clamp_min(0.)/.55,4)*rec.curve(spread/.9,3)
    calibrate=rec.curve(err/.73)*rec.curve(val/.78)
    clock_gate=.04+.96*rate(peak,.15,.91)
    gate=speed*clock_gate*size*calibrate
    strict=gate*rec.curve(pkt/.006,3)*rate(peak,.49,.93)
    P=modes.masks(z.device)
    return dict(view=view,z=z,v=v,u=u,unit=unit,keep=keep,prob=prob,count=den,mass=masses,
               speed=speed,gate=gate,clock=clock_gate,strict=strict,calibrate=calibrate,
               loose=speed*size*calibrate,mask=P)


def safe_field(base,bank,cache,delta=1.,mode="band"):
    # The ray in each orthogonal band depends on the weighted point
    # forecast. The lower projected support includes each compatible law.
    unit=cache["unit"]
    keep=cache["keep"]
    prob=cache["prob"]*keep
    prob=prob/prob.sum(-1,True)
    U=ctr(bank-base[:,:,None])/unit[...,None,None]
    p=(prob[...,None]*U).sum(-2)
    P=cache["mask"]
    if mode=="total":P=P.sum(0,True)
    D=torch.einsum("bti,kij->btkj",p,P)
    size=rms(D)
    axis=D/size[...,None]
    raw=torch.einsum("btki,btci->btkc",axis,U)/16.
    r=cache["v"][...,20].clamp(0.,2.)
    radius=delta*(.009+.12*r)
    low=(raw-radius[:,:,None]).masked_fill(~keep[:,:,None],torch.inf).amin(-1)
    high=(raw+radius[:,:,None]).masked_fill(~keep[:,:,None],-torch.inf).amax(-1)
    step=low.clamp_min(0.)
    correction=(step[...,None]*axis).sum(-2)*unit[...,None]
    loose=p*unit[...,None]
    return ctr(correction),ctr(loose),step.square().sum(-1),(high-low).mean(-1),(low>0).sum(-1)


def apply(base,cache,compact=False):
    view=cache["view"]
    z=cache["z"]
    gate=cache["gate"]
    u=cache["u"]
    unit=cache["unit"]
    delta,loose,promised,width,count=safe_field(base,z[:,:,:,0],cache)
    def step(w=gate,correction=delta):return ctr(base+w[...,None]*correction)
    candidate=step()
    if compact:return candidate
    def alternate(j):return step(correction=safe_field(base,z[:,:,:,j],cache)[0])
    overall=safe_field(base,z[:,:,:,0],cache,mode="total")[0]
    point=step(correction=loose)
    ref=op.component(view,base)
    scalar=op.component(view,base,op=False)
    single=view["values"][:,:,6]
    avg=z[:,:,:,0].mean(2)
    half=step(correction=(loose+delta)*.5)
    same=step(correction=safe_field(base,z[:,:,:,0],cache,delta=0.)[0])
    result=torch.stack((candidate,base,alternate(6),alternate(2),alternate(5),
            step(cache["loose"]),point,step(correction=overall),step(cache["strict"]),
            step(view["w"]),ref,scalar,half,step(cache["speed"]),step(gate,view["values"][:,:,0]-base),
            alternate(1),step(gate,avg-base),step(0.*gate+1.),step(gate,single-base),
            step(gate,view["values"][:,:,3]-base),same,step(cache["clock"])),2)
    # Each ray supports 2 a_j min <d_j,y-b> - a_j^2 on the modeled set.
    margin=gate*(2.-gate)*promised
    distance=rms(candidate-base)/unit
    diagnostics=torch.stack((*u[...,:4].unbind(-1),cache["speed"],cache["mass"],rms(candidate)/unit,
       cache["count"],margin,distance,gate,width,cache["clock"],u[...,6],count,cache["calibrate"]),-1)
    assert result.shape[2:]==(len(STATES),16) and diagnostics.shape[-1]==len(CHECKS)
    assert result.isfinite().all() and diagnostics.isfinite().all()
    return ctr(result),diagnostics
