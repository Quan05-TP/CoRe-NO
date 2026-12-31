"""Matched spectral and geometric recovery under a change of exposure.

An estimate transported from the corners and one fitted locally each
give a proposed response. The relative support of the two experiments
is identified separately from the signs of the proposed changes.
"""
import torch
from . import rule84 as r, controls85 as c
from .design80 import ctr,rms

EPS=1.e-30
NAMES=("Bridge","NoCross","Inverted","NoLocal","NoOuter","ChartOnly","Marginal",
       "Soft","Square","Strict","Stationary","Conservative","NoTrust","ProxyRisk",
       "Movement","WithoutNN","Pure","Blocked","Stress","Amplitude","Tilt","Probe",
       "Shadow","Flat","Passive","Smooth","Low","Gain","Line","Instant","Continuous",
       "History","Scale","Trace","Joint","Warm","Clean","Forward","NoEffect","Strong")
REPORT=("current","history","trust","jump","risk","coherence","phase","front",
        "proxy","change","reliability","spread","size","motion","outer","inner",
        "shift","center","turn","best","chart","score","ambiguity")


def blend(x,y,t):return x+(y-x)*t[...,None]


def cast(q,scale,bound=1.45):
    z=ctr(q)
    return z*(bound*scale/rms(z)).clamp_max(1.)[...,None]


def evaluate(x,g,linear,zf,fd,zt,chart):
    z,unit,context,meta,truth,raw=x
    device=z.device
    pop,near,trust,jump,ext,spread,naive,logits,distance,local,mask=r.posterior(*x)
    pi=logits[:,:,3].softmax(-1)
    scal=unit[:,20:]
    prop=unit[:,:20]
    sig,ang,flow=meta[:,1:2],meta[:,2:3],meta[:,4:5]
    c0=((.48*sig+.33*ang+.19*flow-.36)/.43).clamp(0.,1.)
    scale=scal[...,None]
    rates=prop/prop.mean(1,True).clamp_min(EPS)
    def loss(v):
        err=rms(v[:,:20]-truth*prop[...,None])
        test=rms(truth)*prop
        return err.sum(1,True)/test.sum(1,True).clamp_min(EPS)
    candidates=torch.einsum("btk,btjkd->btjd",pi,z[:,20:])*scale[...,None]
    direction,even,reverse,fixed=candidates.unbind(2)
    history=blend(fixed,direction,c0)
    other=blend(fixed,reverse,c0)
    risk=(pi*distance[:,:,3]).sum(-1)
    shift=(pi*local[:,:,3]).sum(-1)
    gap=(pi*spread[:,:,3]).sum(-1)
    noisy=((risk-.912)/.100).clamp(0.,1.)
    damp=1.-.88*((risk-.972)/.042).clamp(0.,1.)*trust
    fit=(risk.clamp(0.,2.)-.66)/.3
    # The paired geometric head and the same conditional spatial replay
    # can be compared in the fully observed exterior.
    cv=cast(chart,unit)
    q=cv[:,20:]
    past=loss(cv).clamp_max(4.)
    diff=(risk-past)
    evidence=((diff-.012)/.08).sigmoid()
    reliability=((diff-.015)/.035).sigmoid()
    rough=context[:,20:,9]
    shock=context[:,20:,6]
    regime=(1.-trust)
    active=1.-((risk-.63)/.30).clamp(0.,1.)
    # Compare sign evidence in the same measurement units.
    fr=fd[:,20:]
    direct=fr[...,2]*((fr[...,0]-.3)/3.).clamp(.0,1.)
    ratio=(scale.squeeze(-1).log()-prop.mean(1,True).clamp_min(EPS).log()).clamp(-14.,14.)
    size=rms(q)/scal
    energy=((shock-1.42)/.68).clamp(0.,1.)
    sparse=((shock-1.55)/.63).clamp(0.,1.)
    # A local chart is reliable when it reconstructs exterior targets as
    # well as the stationary estimate, or when stationarity is implausible.
    near0=1. if g==4 else 0.
    use=1.-(1.-reliability)*(1.-regime.square()*(.27+.73*fit.clamp(0.,1.)))
    u2=1.-(1.-use)*(1.-regime.pow(1.5)*((ratio.abs()-.65)/1.9).clamp(0.,1.))
    high=1.-(1.-use)*(1.-((risk-.68)/.29).clamp(0.,1.)*(1.-trust.square()))
    u=(.5*use+.5*u2).clamp(.0,1.)
    u=(u*(1.-.66*active*trust)).clamp(.0,1.)
    # If movement cannot be established on a very rough signal, a
    # conservative update still incurs the error of the omitted motion.
    burden=(energy*(.28+.72*(rough+.95).clamp(0.,1.))*(1.-direct)*noisy)
    inhibit=(1.-(.86-.61*near0)*burden).clamp(0.,1.)
    front=zf[:,20:,12]
    inert=zf[:,20:,15]
    reversefront=zf[:,20:,13]
    signed=(front-inert)*direct[...,None]
    neg=(reversefront-inert)*direct[...,None]
    # Bound the additive response relative to the observed motion.
    front0=cast(signed,scal,.27)
    reverse0=cast(neg,scal,.27)
    activefront=direct*(.08+.13*(1.-trust))
    current=q+activefront[...,None]*front0
    current0=q+activefront[...,None]*reverse0
    trace=cast(linear[:,:,c.BASIC.index("Trace")].double(),unit)[:,20:]
    krig=cast(linear[:,:,c.BASIC.index("Kriging")].double(),unit)[:,20:]
    akr=z[:,20:,0,4]*scale
    ck=zt[:,20:,8]
    self0=zt[:,20:,7]
    localfit=.48*krig+.25*akr+.27*self0
    # Base interpolation: same laws, measurement tensors and dynamic
    # coefficients in the forward, reversed and suppressed estimates.
    def mode(a,b,w,decay=1.):
        return blend(a,b,w)*(decay[...,None] if torch.is_tensor(decay)else decay)
    main=mode(history,current,u,inhibit)
    flat=mode(fixed,q,u,inhibit)
    inv=mode(other,current0,u,inhibit)
    mix=mode(history,current,u)
    wide=mode(history,current,high,inhibit)
    narrow=mode(history,current,use,inhibit)
    calm=mode(fixed,current,u,inhibit)
    base=mode(history,q,u,inhibit)
    anchor=mode(history,current,reliability)
    alt=mode(history,localfit,u,inhibit)
    tilt=mode(history,current,evidence)
    fallback=mode(localfit,current,.68+u*.22)
    test=mode(history,fallback,u2,inhibit)
    lower=mode(history,localfit,noisy*trust*.72)
    side=mode(history,krig,((risk-.86)/.14).clamp(.0,1.)*trust*(1.-u))
    shape=mode(side,current,u,inhibit)
    target=mode(history,mode(localfit,q,reliability),u,inhibit)
    conservative=main*damp[...,None]
    p=mode(fixed,direction,c0.square())
    a=(trust*noisy*(1.-reliability)*(1.-direct)).clamp(0.,1.)
    linear0=mode(history,.7*krig+.3*akr,a)
    rough0=(rough+.34).clamp(0.,1.)
    quiet=main*(1.-.9*rough0*noisy)[...,None]
    stable=main*(1.-noisy.square()*(1.-trust)*.55)[...,None]
    contrast=activefront*.75
    small=mode(history,blend(localfit,current,.67+.33*evidence),high,inhibit)
    tube=mode(history,mode(q,front,direct*.23),u)
    level=mode(history,q,regime,1.)
    spread1=mode(history,current,((diff+.005)/.019).sigmoid(),inhibit)
    power=(1.-inhibit)*inhibit
    dcog=mode(history,current,u2)
    out=torch.stack((main,flat,inv,base,calm,current,history,wide,narrow,spread1,
            mode(history,q,evidence),conservative,anchor,target,tube,alt,fixed,shape,
            stable,quiet,tilt,lower,test,mix,mode(fixed,q,evidence),small,linear0,
            side,mode(history,front,u),level,mode(p,current,u),mode(history,q,u**2),
            mode(history,ck,u),mode(history,trace,u),dcog,mode(history,current,high),
            mode(history,q,u),direction,mode(fixed,q,u),mode(history,current,u2,inhibit)),2)
    dy=main-flat
    mag=rms(dy)/scal
    polarity=r.dot(main,flat)
    values=(u,damp,trust,jump,risk,shift,c0,direct,past,mag,reliability,gap,
        size,rms(signed)/scal,rms(history)/scal,inhibit,ratio,rms(main)/scal,
        polarity,diff,rms(current-q)/scal,ext,rms(history-q)/scal)
    report=torch.stack(torch.broadcast_tensors(*values),-1)
    assert out.size(2)==len(NAMES)and report.size(-1)==len(REPORT)
    return out,report
