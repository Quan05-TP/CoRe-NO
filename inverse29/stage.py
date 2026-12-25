"""Predictive decision with separate level and increment models.

A bank evaluated once per exterior history can be reused across readers.
The neural direction and all of its decision moments are fitted afresh
for each paired checkpoint. No operation normalizes over query rows.
"""
import torch
import numpy as np
from . import packet, plume, physics, generators, value, bridges
from transport28 import ambiguity as A
from continuum25 import calibrate as C


def lag(mode,device):
    _,g=physics.graph(mode)
    j,l=np.nonzero(g@g.T==-1.)
    t=j<l
    a,b=g[j[t]].T,g[l[t]].T
    # Align each pair in temporal order, even on irregular masks.
    starts=physics.graph(mode)[0][:len(g),2]
    first=starts[j[t]]<starts[l[t]]
    pair=np.stack((np.where(first,a,b),np.where(first,b,a)))
    return torch.as_tensor(pair,device=device,dtype=torch.double)


def describe(x,bank):
    pw,ad,t,past,same,path,control=bank
    packet_mu,fit=packet.posterior(x,pw)
    flow_mu,adv=plume.estimate(x,ad)
    reverse,_=packet.posterior(x,past)
    uniform,signal=plume.estimate(x,same)
    br,ev=bridges.estimate(x,path)
    uni,equal=bridges.estimate(x,control)
    first,second=x.double()@t
    corr=(first*second).mean(1,keepdim=True)/(value.magnitude(first)*value.magnitude(second))
    return (packet_mu,fit[:,:1],flow_mu,adv[:,:1],corr,reverse,uniform,signal[:,:1],
            br,ev,uni,equal)


def build(mode,device):
    return (packet.whiten(packet.build(mode,32768,device)),plume.build(mode,device),lag(mode,device),
            packet.whiten(packet.build(mode,32768,device,reverse=True)),plume.build(mode,device,1.),
            bridges.build(mode,device),bridges.build(mode,device,True))


def source(mode,cal,device):
    # Each H25 family has 8 files, 24 distinct simulations per file,
    # 32 quartets per simulation. Allocate four whole simulations per
    # file to decision fitting, holding the remaining 20 for reliability.
    # Use a single member from a quartet and keep the associated group
    # entirely in one partition. The three additional source families
    # use disjoint random draws, in the same proportions.
    x,_,y,_=cal
    old=torch.cat([x,y],1).view(3,8,24,32,4,91)[:,:,:,:,0]
    aug=generators.bank(mode,6144,device,8126291)
    more=torch.stack([torch.cat([v[:,0,:75],C.core(v[:,0,75:])],1)for v in aug])
    support=torch.cat((old[:,:,:4].reshape(-1,91),more[:,:1024].reshape(-1,91)))
    remain=torch.cat((old[:,:,4:].reshape(-1,91),more[:,1024:].reshape(-1,91)))
    table=torch.cat([support,remain])
    assert len(table)==36864 and len(support)==6144
    return table[:,:75].contiguous(),table[:,75:].contiguous(),len(support)


def direct(initial,notes,parts,style):
    radial,peak,plume_mu,agreement,lag1,reverse,uniform,signal,br,ev,uni,equal=parts
    if style=="LockSpeed":
        plume_mu,agreement=uniform,signal
        br,ev=uni,equal
    if style in ("NoDrift","NoDirectional","NoRoll","NoBridge"):
        br,ev=br*0.,ev*0.
    if style=="NoFlank":
        ev=torch.cat([ev[:,:4]*0.,ev[:,4:]],1)
    if style=="ReversePath":radial=reverse
    unit=notes[:,76:77].clamp_min(1.e-20)
    train,pulse,thermal,per=notes[:,64:68].split(1,1)
    dt=notes[:,71:72]
    soft=torch.sigmoid
    top=lambda *scores:torch.cat(scores,1).amax(1,keepdim=True)
    null=torch.zeros_like(train)
    lead=per-top(train,pulse,thermal,null)
    stable=soft((lead-6.)/1.55)
    left=soft((train-4.)/2.)
    pulse_fit=notes[:,69:70]*((peak-.36)/.43).clamp(0.,1.)
    strength=soft((agreement-.23)/.061)
    persistent=soft((lag1-.40)*8.)
    overlap=soft((thermal-top(train,pulse,per,null)-3.)/1.42)
    rare=soft((-top(train,pulse,thermal,per)-3.)/2.5)
    sharp=soft((peak-.50)/.063)
    drift=overlap*strength*(1.-soft((train-3.)/1.6))
    tiny=soft((.105-dt)/.024)
    phase=soft((dt-.34)/.08)
    fast=drift*(.24+.76*phase)*sharp
    translated=A.bounded(radial,unit*2.)
    if style in ("NoPacket","NoDirectional","NoPulse"):
        pulse_fit=pulse_fit*0.
    if style in ("NoDrift","NoDirectional","NoRoll"):
        fast=fast*0.
    if style=="NoWave":stable=stable*0.
    proposed=initial+.29*pulse_fit*(translated-initial)
    reported=A.bounded(notes[:,:16],unit*1.55)
    neural=left*soft((train-per)/2.)*(1.-notes[:,69:70])*(1.-tiny)
    if style=="NoStudy":neural=neural*0.
    proposed=proposed+.58*neural*(reported-proposed)
    smooth=notes[:,48:64]
    gentle=tiny*persistent*soft((thermal-1.)/2.2)*strength
    if style=="NoRoll":gentle=gentle*0.
    proposed=proposed+gentle*(1.38*smooth-proposed)
    # Coherent displacement must compete with the null and a collection
    # of source-dependent directions in both the level and edge spaces.
    flank=ev[:,:4].mean(1,keepdim=True)
    align=soft(16.*flank)
    motion=soft((ev[:,5:6]-.46)*11.)
    wave_margin=top(per,pulse)-top(thermal,train,null)
    conditional=soft((1.6-wave_margin)/1.32)
    eta=(1.-notes[:,69:70])*(1.-stable)*soft((3.5-train)/1.45)*conditional
    reliability=motion*(.24+.76*align)
    transfer=eta*(.2+.8*sharp)*reliability
    if style in ("NoDrift","NoDirectional","NoRoll","NoBridge"):transfer=transfer*0.
    proposed=proposed+.38*fast*phase*(plume_mu-proposed)
    proposed=proposed+transfer*phase*(br-proposed)
    bad=rare*(1.-.15*persistent)
    support=1.-.88*bad
    # Low-resolution motion with a failed flank prediction and weak
    # support on every structured family permits only a small response.
    unexplained=(1.-sharp)*(1.-soft((top(train,pulse,per)-3.)/1.9))
    support=support*(1.-.67*unexplained*soft(-18.*flank))
    if style=="NoReject":support=torch.ones_like(support)
    candidate=br*(.75+.50*align)*conditional
    diagnostics=torch.cat([peak,agreement,lag1,stable,gentle,support,ev,candidate],1)
    return proposed,diagnostics

def dispatch(x,base,notes,diag,law,rule,style):
    if style in ("NoPrior","RawOnly","Mean","Hard","Static"):
        return base,notes
    if style=="NoValue":
        out=notes.clone()
        base=base*diag[:,5:6]
        out[:,16:32]=base
        out[:,32:48]=base
        out[:,79]=0.
        return base,out
    parts=value.decide(x,base,notes,law,rule,diag,style)
    _,out,weights=parts
    stable,gentle,support=diag[:,3:6].split(1,1)
    coherent=notes[:,69:70]*diag[:,:1]
    keep=1.-(1.-stable)*(1.-gentle*.84)*(1.-coherent*.48)
    def correct(t):
        return (keep*base+(1.-keep)*t)*support
    a,b=correct(out[:,16:32]),correct(out[:,32:48])
    final,ratio=A.action(a,b,rule.basis,rule.owner)
    out[:,16:32],out[:,32:48]=a,b
    out[:,79]=ratio.mean(1)
    return final,out


def joined(parts):
    return tuple(torch.cat(seq,0)for seq in zip(*parts))


def subset(rows,i):
    return tuple(a[i]for a in rows)


def prepare(net,x,context,travel):
    style=net.rule.style
    raw,q=joined(net.source(a) for a in x.split(512))
    initial,notes=net.rule.combine(context,C.core(raw)/40.)
    direct_mu,diag=direct(initial,notes,travel,style)
    if style in ("NoPrior","RawOnly","Mean","Hard","Static"):
        direct_mu=initial
    return raw/40.,q[:,:6],direct_mu,notes,diag


def resolve(net,x,pred,law):
    raw,q,base,notes,diag=pred
    batches=[]
    for i in range(0,len(x),1024):
        s=slice(i,i+1024)
        batches.append(dispatch(x[s],base[s],notes[s],diag[s],law,net.rule,net.rule.style))
    mu,out=joined(batches)
    return raw.index_copy(1,net.core,mu.to(raw)),q,out


def moments(net,x,y,n,pred):
    base,notes=pred[2:4]
    return value.library(x[:n],y[:n],notes[:n],base[:n],net.rule,pred[-1][:n])


def static_context(rule,x,bank,batch=384):
    context=joined(rule.evidence(a)for a in x.split(batch))
    travel=joined(describe(a,bank)for a in x.split(batch))
    return context,travel


def isolator(net,x,law,reference,bank):
    # Compare the *whole* action, including packet recovery and the
    # conditional policy. Repeat one row, permute others, and evaluate
    # one in isolation, recomputing all exterior features from scratch.
    seq=torch.arange(16,-1,-1,device=x.device)
    values=[]
    for j in (seq,seq*0+8,seq[8:9]):
        c,t=static_context(net.rule,x[j],bank)
        pred=prepare(net,x[j],c,t)
        out=resolve(net,x[j],pred,law)
        diffs=[]
        for a,b in zip(out[:2],reference[:2]):
            err=(a-b[j]).abs()/(1.+b[j].abs())
            diffs.append(err.max().item())
        values.append(diffs)
    assert np.isfinite(values).all()
    if np.max(values[:2])>3.e-4:
        raise ArithmeticError(("composition",values))
    return values


def evidence_features(x,v,p,d):
    # Conditional event estimates use dimensionless features observable
    # before the field is known. Encountering a new type of input can
    # invalidate any probability. Expose the support diagnostic as well.
    a=value.signals(x,v,d)
    rate=v[:,76:77].clamp_min(1.e-18)
    r=p.double()/rate
    e=value.magnitude(r)
    halves=r.reshape(-1,2,2,2,2).square().mean((2,4)).flatten(1).sqrt()
    diff=value.magnitude(v[:,32:48]-v[:,16:32])/rate
    f=torch.cat([a,d[:,0:3],d[:,3:5]*.35,(e+.002).log()*.55,
                 (halves+.01).log()*.17,diff.asinh()*.37],1)
    return f.clamp(-10.,10.)


def learn_events(x,p,q,y,v,d):
    feats=evidence_features(x,v,p,d)
    label=C.skill_event(p.double(),y.double())
    k=torch.cat([feats,q[:,:5].double()],1)
    # Equally weighted family subsample at fixed stride within a group.
    # All samples are from a disjoint probability calibration partition.
    return (C.logistic(k,label),C.support(feats),
            feats[::4].contiguous(),label[::4].contiguous(),label.mean(0))


def chance(cal,x,p,q,v,d):
    clf,support,ref,success,rate=cal
    f=evidence_features(x,v,p,d)
    par=C.success(torch.cat([f,q[:,:5].double()],1),clf)
    ratio,inside=C.distance(f,support)
    def estimate(t):
        dist=t.square().sum(1,keepdim=True)+ref.square().sum(1)[None]-2.*t@ref.T
        w=torch.softmax(-.5*dist/.74**2,1)
        weight=.76/(1.+22.*w.square().sum(1,keepdim=True))
        return weight,w@success
    lam,freq=joined(estimate(a)for a in f.split(768))
    ordinary=par+lam*(freq-par)
    # Report both an interpolation and an extrapolation-sensitive score.
    # Chance thresholds apply only to improvement on the actual output.
    possible=C.skill_event(p.double(),p.double())
    safe=.5+inside[:,None]*(ordinary-.5)
    return ordinary.clamp(0.,1.)*possible,safe.clamp(0.,1.)*possible,inside,rate
