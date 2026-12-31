"""Select recoverable components of a hidden response from external diagnostics.

Scores for all interventions use the same fitted laws and their clock
costs. No future packets enter. A second fit is earned by its agreement
on paid data, separately from the amplitude and direction of its answer.
"""
import torch
from . import state94 as s, movie94 as m
from .design80 import ctr,rms
from .bridge89 import blend


ROLES=("Active","NoState","Initial","Innovation","Reversed","Spatial","Full",
       "Soft","First","Second","Hard","Coherent","Holdout","Measurement","Uncertain",
       "First144","First176","OffGrid","Match","OneBasis","Stable","Simple","Robust",
       "Evidence","Masked","Confirmed","Curve","Dynamic","NoPhase","Zero","Loose",
       "Unconditional","Past","Posterior","Conditional","Extension")
REPORT=("fit","held","packet","peak","size","diff","band","inner","gain","cost",
        "clock","family","domain","branch","spread","best","trust","identifiable",
        "uncertainty","temporal","law","vote","confidence","weight","noise","parameter0",
        "parameter1","damping","supported","energy")


def top(x,i):
    u=i[...,None,None].expand(*i.shape,1,x.size(-1))
    return torch.gather(x,2,u).squeeze(2)


def curve(x,power=2):
    return 1./(1.+x.pow(power))


def profiler(z,v,scale):
    assert z.shape[2:]==(6,len(m.NAMES),16) and v.shape[2:]==(6,len(s.META))
    fit,held,u,peak,mag,shift,risk=(v[...,k]for k in (3,4,8,14,10,11,20))
    # Underestimated noise is common on discretized state hypotheses.
    # Use three independent diagnostics of failure, without estimating
    # a scale from the hidden response.
    penalty=(.23*(fit+.000005).log()+.26*(held+.0004).log()+.51*(u+.00004).log()
             -.12*peak.log()+.50*(mag-1.75).clamp(0.,4.))
    prob=(-6.*penalty).softmax(-1)
    choice=penalty.argmin(-1)
    def pick(k):return top(z[:,:,:,k],choice)
    m0=pick(0)
    m1=pick(1)
    mean=lambda x:(x*prob[...,None]).sum(2)
    avg=mean(z[:,:,:,0])
    spread=(prob*rms(z[:,:,:,0]-avg[:,:,None])).sum(-1)/scale
    packet=mean(z[:,:,:,6])
    partial=mean(z[:,:,:,3])
    inverted=mean(z[:,:,:,5])
    initial=mean(z[:,:,:,1])
    v0=top(v,choice)
    tr,val,w,amp,topprob,noise,err=(v0[...,k]for k in (3,4,8,10,14,19,20))
    # Trust must account for phase aliasing and variation across the
    # entire retained family. The band is a scale diagnostic only.
    law=curve(tr/.0025,3)*curve(val/.44)*curve(w/.011)
    clock=topprob
    hit=curve((amp-1.4).clamp_min(0.)/.56)*curve(spread/.65)
    support=law*hit
    witness=curve(err/.60)*curve(tr/.004,3)*curve(w/.013)
    trust=support*(.65+.35*clock)
    recover=support*clock*curve(err/.63)
    confident=clock*curve(tr/.003)*curve(w/.014)
    inner=choice%3
    p1=prob[:,:,:3].sum(2)
    p2=1.-p1
    first=penalty[:,:,:3].argmin(2)
    second=penalty[:,:,3:].argmin(2)+3
    reject=penalty.new_tensor([0.,1.,0.,0.,1.,0.])*1.e6
    off=(penalty+reject).argmin(2)
    match=(penalty+1.e6-reject).argmin(2)
    # Fixed-geometry tests refit neither state nor fallback.
    def arm(i):
        a=top(v,i)
        conf=curve(a[...,3]/.0025,3)*curve(a[...,4]/.44)*curve(a[...,8]/.011)
        return top(z[...,0,:],i),conf*(.65+.35*a[...,14])
    A=arm(first)
    B=arm(second)
    left=arm(first*0)
    right=arm(first*0+2)
    avoid=arm(off)
    direct=arm(match)
    passive=arm(choice)
    history=arm(held.argmin(2))
    forecast=arm(u.argmin(2))
    score=(penalty*prob).sum(-1)
    dt=v0[...,6]
    branch=choice//3
    prev=mean(z[:,:,:,2])
    # Repeated computations of the same state can be misleading when
    # the past solution moves with a nearly stationary law.
    uncertainty=spread+err+v0[...,9]
    weight=confident*curve(uncertainty/.70)
    priordiff=rms(avg-packet)/scale
    current=trust*(.18+.82*clock)
    hard=((tr<.0018)&(val<.40)&(w<.009)&(amp<1.85)&(topprob>.52)).to(v)
    smooth=curve(tr/.003,3)*curve(val/.44)*curve(w/.009)
    robust=curve(tr/.003,3)*curve(val/.34)*curve(w/.011)*(.20+.80*clock)*hit*curve(err/1.10)
    loose=curve(tr/.008)*curve(val/.44)*curve(w/.026)*(.12+.88*clock)
    extension=curve(tr/.003)*curve(w/.01)*clock*curve((rms(avg)/scale-1.4).clamp_min(0.)/.6)
    constant=trust*0.
    schema=((avg,current),(packet,current),(initial,current),(partial,current),(inverted,current),
            (avg,constant),(avg,constant+1.),(avg,trust),A,B,(avg,hard),(avg,recover),
            history,forecast,(avg,witness),left,right,avoid,direct,passive,(avg,confident),
            (avg,smooth),(avg,robust),(m0,current),(avg,clock),(avg,weight),
            (avg,law*hit),(avg,robust),(packet,robust),(avg,constant),(avg,loose),
            (avg,constant+1.),(prev,robust),(avg,hit*witness),(avg,trust*clock),(avg,extension))
    value,mix=map(lambda a:torch.stack(a,2),zip(*schema))
    stats=torch.stack(torch.broadcast_tensors(tr,val,w,clock,amp,v0[...,11],err,noise,
          v0[...,23],score,dt,v0[...,25],inner,branch,spread,prob.amax(-1),trust,recover,
          uncertainty,v0[...,9],law,p1,confident,current,priordiff,*v0[...,:3].unbind(-1),robust,
          v0[...,15]),-1)
    assert len(REPORT)==stats.size(-1) and mix.shape[2]==len(ROLES)
    assert stats.isfinite().all()and value.isfinite().all()and mix.isfinite().all()
    return value,mix,stats


def apply(state,basic,nophase=None):
    y,a,stats=state
    out=blend(basic[:,:,None],y,a)
    if nophase is not None:
        i=ROLES.index("NoPhase")
        out[:,:,i]=blend(nophase,y[:,:,i],a[:,:,i])
    out[:,:,ROLES.index("Zero")]=0.
    return out,stats
