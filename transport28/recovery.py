"""Use within-sensor temporal roughness to distinguish cadence and loss of support.

Fit a single exterior with unknown units. Four admissible families are
a learned nonstationary source, an oscillatory transfer, a long roll
and an unresolved interior. For the first three, the exact family priors
are supplied to direct controls as well.
"""
import torch
from . import ambiguity as D


def mixture(e,props,t,delta,variant):
    train,wave,drift,decay=e.split(1,1)
    speed,phase,width,roll=props.split(1,1)
    # The candidate launch should explain the observations better than
    # both a source emulator and short-range variation.
    margin=wave-torch.maximum(torch.maximum(train,drift),decay)
    wave_gate=torch.sigmoid((margin-17.)/3.)
    coherent=torch.sigmoid((drift-decay-7.)/3.)*torch.sigmoid((width-1.3)/.17)
    # If level differences in one frame are large relative to the
    # available trajectory, an extrapolated drift can change sign
    # or direction. Decay the drift continuously in that ratio.
    local=coherent/(1.+(delta/.11).pow(6))
    supported=torch.sigmoid((train-48.)/6.)*torch.sigmoid((train-decay+5.)/5.)
    fit=supported*torch.sigmoid((train-drift+19.)/5.)
    # A motion at short spacing may be identifiable independently of
    # a regular-spacing propagator. Its amplitude vanishes with rate.
    slow=torch.sigmoid((train-90.)/7.)+torch.sigmoid((.14-delta)/.018)
    slow=slow.clamp_max(1.)
    if variant=="NoSupport":
        fit=slow=fit*0.+1.
    if variant=="NoWave":
        wave_gate=wave_gate*0.
    if variant=="NoDrift":
        local=local*0.
    if variant=="Unrestricted":
        local=coherent
    if variant=="Soft":
        fit=torch.sigmoid((train-decay+6.)/8.)
    transfer=local*(1.-t)
    base=t*fit+(1.-t)*(1.-local)*slow
    null=(1.-wave_gate)*(1.-transfer-base)
    mass=torch.cat(((1.-wave_gate)*base,wave_gate,(1.-wave_gate)*transfer,null),1)
    if variant=="Max":
        mass=torch.nn.functional.one_hot(mass.argmax(1),4).to(e)
    return mass


class Rule(D.Rule):
    def cues(self,x):
        e,u,d,props,rate=super().cues(x)
        a=x.double()
        z=a-a.mean(1,keepdim=True)
        delta=rate/z.square().mean(1,keepdim=True).sqrt().clamp_min(1.e-18)
        return e,u,d,props,rate,delta

    def forecast(self,e,u,d,props,rate,delta,net,t,weak):
        name=self.style
        t=t.double()
        p=net.double()
        alt=weak.double()
        mass=mixture(e,props,t,delta,name)
        wave=D.bounded(u[:,1],rate*3.)
        drift=D.bounded(u[:,2],rate*1.8)
        if name=="NoBand":
            drift=drift.mean(-1,keepdim=True).expand_as(drift)
        if name=="Diffuse":
            p=u[:,0]
        w,g,h,q=mass.split(1,1)
        base=w*p+g*wave+h*drift
        # Exposure to parameter ambiguity is proportional to uncertainty
        # about support. Both endpoints coincide for resolved periodic
        # waves. For a very short cadence the correction is O(rate).
        concentration=mass[:,:3].square().sum(1,keepdim=True)
        eps={"Large":.45,"Small":.10,"Hold":1.}.get(name,.23)
        uncertainty=.64+.36*concentration
        gap=(p-alt)*t
        correction=p-eps*gap
        second=w*correction*uncertainty+g*wave+h*drift*uncertainty
        if name=="Control":
            second=base
        out,ratio=D.action(base,second,self.basis,self.owner,name)
        if name=="NoCorrection":
            out=p
        if name=="Shrink":
            out=.77*w*p+g*wave+h*drift
        if name=="Average":
            out=.5*(base+second)
        if name=="Alternative":
            out=second
        info=torch.cat([e,props,mass,t,rate,concentration,ratio.mean(1,keepdim=True)],1)
        return out,base,second,info
