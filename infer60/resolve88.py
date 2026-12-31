"""Separate partial identification of amplitude and direction at deployment.

Estimate the median response by reconciling independent spatial scales,
transferred dynamics and learned geometry. Pool directions after estimating
self-identified reliability. No information flows between current requests.
"""
import torch
from . import rule84 as rule, controls85 as control,front87 as front,transport86 as scale
from .design80 import rms,ctr

EPS=1.e-30
LINEAR=("Kriging","Trace","TraceJ0","LawBest","Transport","Adaptive","Static")
NAMES=("Resolve","WithoutMotion","Reverse","WithoutFront","WithoutPhase",
       "WithoutChart","NoExposure","NoShrink","Consensus","Replay","NoLikelihood",
       "Angular","NoPast","Nearest","Adaptive","History","LocalRule","Hard",
       "Contour","Radial","Motion","NoGate","AdaptOnly","Clipped","Stretch",
       "PerCorner","Proxy","Median","Voted","Heavy","Light","Simple")
DETAILS=("exposure","jump","trust","ambiguity","support","scale","vote","gain",
         "phase","motion","hazard","chart","stationary","offset","direction","size")
L=len(LINEAR)
FS=5
TS=4
P=25
K=P+1+L+FS+TS
D=torch.double


def votes(x,g,linear,zf,fd,zt,chart):
    # x consists only of the proxy records and the actual paid packets.
    z,scale,context,meta,target,raw=x
    def normalize(t):
        v=ctr(t)/scale[...,None,None]
        return v*(1.45/rms(v)).clamp_max(1.)[...,None]
    baseline=normalize(linear[:,:,[control.BASIC.index(k)for k in LINEAR]].double())
    cv=normalize(chart[:,:,None])
    # Independent marginals, directional front and unpaired controls.
    a=normalize(zf)
    fixed=a[:,:,[15,7,3,20,21]]
    motion=a[:,:,[12,4,0,20,21]]
    reverse=a[:,:,[13,5,1,20,21]]
    zt=normalize(zt[:,:,[0,7,8,4]])
    other=torch.cat((cv,baseline,fixed,zt),-2)
    independent=torch.cat((z[:,:,3],other),-2)
    assert independent.size(-2)==K
    r=scale[:,:20]
    target_scale=r*rms(target)
    y=target
    u=independent[:,:20]
    v=independent[:,20:]
    delta=rms(u-y[:,:,None])
    costs=r[...,None]*delta
    total=target_scale.sum(1,True).clamp_min(EPS)
    # The loss of every expert is measured with the same observation price.
    hist=costs.sum(1)/total
    by=costs.unflatten(1,(4,5)).sum(2)/target_scale.unflatten(1,(4,5)).sum(2).clamp_min(EPS)[:,:,None]
    spread=by.clamp_max(4.).std(1)
    sim,trust,jump,external=rule.weights(context)
    near=(sim@costs)/(sim@target_scale[...,None]).clamp_min(EPS)
    lw=(sim@r[...,None]).squeeze(-1)
    exposure=(scale[:,20:].log()-lw.clamp_min(EPS).log()).clamp(-14.,14.)
    # Mean response amplitudes can shift even when normalized kernels do not.
    rough=context[:,20:,9]
    trend=context[:,20:,5]
    size=rms(v)
    pause=exposure.abs()
    init=z.new_tensor([.26,.09,.21,.06,.20,.08,.10]+[.16]*6+[.16]*6+[.07]*6+
                [1.]+[.16]*L+[.20]*FS+[.18]*TS)
    prior=init.log()
    smooth=hist.clamp_max(4.)
    lg=lambda t:(t.clamp(0.,5.)+.04).log()
    B,T=trust.shape
    loss=.72*lg(smooth[:,None])+.28*lg(near)
    # Spectral phase evidence controls the direction separately from the
    # proxy risk, keeping each nuisance fit fixed across interventions.
    coeff=((.48*meta[:,1]+.33*meta[:,2]+.19*meta[:,4]-.34)/.44).clamp(0.,1.)
    phase=coeff[:,None]*trust.sqrt()
    phase0=z[:,20:,0]-z[:,20:,3]
    inv=z[:,20:,2]-z[:,20:,3]
    f=fd[:,20:]
    travel=(f[...,2]*((f[...,0]-.4)/3.2).clamp(0.,1.)).clamp(0.,1.)
    fr=motion[:,20:]-fixed[:,20:]
    rev=reverse[:,20:]-fixed[:,20:]
    signals=((1.-trust)*.78+.22*travel).clamp(0.,1.)
    flow=fr*travel[...,None,None]
    def join(pa,fa):
        return torch.cat((pa,torch.zeros_like(v[:,:,P:P+1+L]),fa,torch.zeros_like(zt[:,20:])),2)
    phase1=phase0*phase[...,None,None]
    b=v+join(phase1,flow)
    c=v+join(inv*phase[...,None,None],rev*travel[...,None,None])
    inert=raw[:,20:,3].clamp_max(6.)-1.
    over=torch.cat((inert.clamp_min(0.),(size[:,:,P:]-.94).clamp_min(0.)),-1)
    # Recover scale-dependent shifts by soft comparisons. A geometry-only
    # estimator has weak support under stationary repeatable waves but
    # its current packet remains valid across a local regime change.
    idx=torch.arange(K,device=v.device)
    classical=(idx>=P+1)&(idx<P+1+L)
    fixed_prior=(idx==2)|(idx==4)|classical|(idx>=P+1+L)|(idx==P)
    spatial=(idx<P)&(idx>=7)
    head=idx==P
    score=-26.*loss+prior-2.1*spread[:,None]-3.*over
    lag=trust*.74+.26/(1.+(pause/2.).square())
    # Predictability of spatial change and quiet-target fallback are not
    # forecast probabilities. They are fitted on different parts of history.
    fit=(score.softmax(-1)*smooth[:,None]).sum(-1)
    quiet=((fit-.89)/.115).clamp(0.,1.)
    region=torch.maximum(1.-lag,quiet*.80)
    k=(.20+.80*quiet)
    # Within the current part of the mixture no labels are used.
    shiftprior=((idx==P)*2.25+(idx==2)*.7+(idx==4)*.45+(idx==6)*.30+classical*.18)
    fallback=prior+shiftprior*.82-2.3*over-.35*spread[:,None]
    fallback=fallback.masked_fill(~(fixed_prior|(idx==6)),-torch.inf)
    core=score.softmax(-1)
    robust=(-18.*lg(smooth)[:,None]+prior-2.6*spread[:,None]-4.*over).softmax(-1)
    def read(a,weights):return (a*weights[...,None]).sum(-2)
    w0=fallback.softmax(-1)
    history=read(b,core)
    filtered=read(v,core)
    local=read(b,w0)
    h=read(v,w0)
    # A selection by individual column is not equivariant under a change
    # of units. All coefficients below use unitless packet statistics.
    conf=phase+(1.-phase)*trust
    def mix(part,rule0=region,wx=w0,cx=core):
        return read(part,torch.lerp(cx,wx,(rule0*k)[...,None]))
    basic=mix(b)
    plain=mix(v)
    movement=rms(basic-plain)
    ref=(size*core).sum(-1)
    direction=(basic*plain).mean(-1)/(rms(basic)*rms(plain))
    risk=quiet*lag*(1.-phase)
    damp=(1.-.85*risk)
    smooth0=basic*damp[...,None]
    noChart=score.masked_fill(head,-torch.inf).softmax(-1)
    noTest=fallback.masked_fill(head,-torch.inf).softmax(-1)
    combined=torch.lerp(core,w0,(region*k)[...,None])
    # Approximate geometric median in normalized target space.
    def median(weights,part):
        mean=read(part,weights)
        for _ in range(5):
            a=weights/(rms(part-mean[:,:,None])+.012)
            mean=read(part,a/a.sum(-1,True))
        return mean
    hard=read(b,(score*3.).softmax(-1))
    near0=read(b,(-25.*lg(near)+prior-3.*over).softmax(-1))
    small=read(b,(-11.*loss+prior-2.*over).softmax(-1))
    simple=read(b,(-24.*lg(smooth)[:,None]+prior).softmax(-1))
    current=region[...,None]
    soft=history*(1.-current)+local*current
    trend0=(1.-trust).clamp(0.,1.)
    mixout=filtered+direction[...,None]*(basic-filtered)
    chart0=v[:,:,P]
    curve=.5*(h+chart0)
    direct=(lag.square()*k)[...,None]
    # Correct the magnitude of the response on the historical proxies,
    # independently for each column, ridge-regularized toward unity.
    num=(u*y[:,:,None]).mean(-1)
    den=(u*u).mean(-1)
    rel=r/(r.mean(1,True)+EPS)
    tmp=(rel[...,None]*den).sum(1)
    adj=((rel[...,None]*num).sum(1)+.15*tmp)/((1.15*tmp).clamp_min(EPS))
    gain=adj.clamp(.0,1.2)
    gain0=read(b*gain[:,None,:,None],combined)
    anchor=read(v,(-26.*lg(smooth[:,None])+prior).masked_fill(idx>6,-torch.inf).softmax(-1))
    gap=(f[...,0]-3.).clamp(-6.,6.).sigmoid()*travel
    wave=curve+gap[...,None]*.20*(motion[:,20:,0]-curve)
    restore=basic+(curve-basic)*(1.-trust[...,None])
    front0=mix(v+join(0.*phase1,flow))
    spectral=mix(v+join(phase1,0.*flow))
    extra=basic+(.22*travel)[...,None]*(motion[:,20:,0]-basic)
    def shrink(t):return damp[...,None]*t
    ans=(smooth0,shrink(plain),shrink(mix(c)),shrink(spectral),shrink(front0),
            shrink(mix(b,region,noTest,noChart)),shrink(history),basic,shrink(small),simple,
            shrink(mix(b,region,w0,robust)),shrink(mixout),local,near0,soft,history,restore,hard,
            wave,anchor,extra,read(b,core),gain0,shrink(gain0),simple+(basic-simple)*1.2,
            read(b,(-18.*lg(by.amax(1))[:,None]+prior).softmax(-1)),filtered,median(combined,b),
            shrink(median(combined,b)),shrink(torch.lerp(basic,curve,region[...,None])),
            shrink(torch.lerp(history,h,(quiet*(1.-trust))[...,None])),chart0)
    pred=torch.stack(ans,2)
    detail=torch.stack((exposure,jump,trust,quiet,fit,damp,ref,(combined*gain[:,None]).sum(-1),
                   phase,travel,risk,combined[:,:,P],combined[:,:,:P].sum(-1),movement,direction,rms(smooth0)),-1)
    assert pred.shape[-2]==len(NAMES) and len(DETAILS)==detail.shape[-1]
    return pred*scale[:,20:,None,None],detail
