"""Exterior-conditional transport of projected response distributions.

A source case supplies coordinates of an observed *outcome* relative to
that case's prediction frame. A target case supplies only directions and
exterior features. Transport coordinates into that new frame. The energy
orthogonal to the selected subspace is preserved in the risk. No basis
on the unmeasured orthogonal complement is required.
"""
import torch
from .laws import rms,bound,cosine
from transport28.ambiguity import represent


def stack(v):
    return torch.cat(tuple(v),1)


def weights(fields,laws,style):
    net,particles,views,q=fields
    (g,p,cycle,shot,rev,flat,sp,plume,rigid,sc,local,bridge,locked,flank,proof)=laws
    r,s,t,lag,coh,peak,recent,noise,aa,spatial,hot,grad,agree,hor,dis=g.split(1,1)
    sig=torch.sigmoid
    # Exact aperture is a positive control. Accept only against both
    # a nuisance covariance and a phase-agnostic version of the carrier.
    power=cycle[:,:1]
    contrast=power-cycle[:,1:2]
    # Contrast with the pulse in the same 74-dimensional measure.
    # A positive wave score against a rough null alone is insufficient.
    odds=cycle[:,8:9]-sp[:,1:2]/.53
    periodic=sig((power-3.)*1.8)*sig(contrast*2.8)*sig((odds-27.)/3.8)
    radial=sig((sp[:,:1]-.68)*27.)*sig((t-.62)*10.)*sig((.49-lag)*8.)
    # Spatially stratified layers, coherent changes at matching levels.
    # Opposite polarity and a new orientation are always eligible.
    slow=sig((.14-t)*39.)*sig((lag-.75)*13.)
    cap=sig((hot-1.55)*8.)*sig((.29-spatial)*17.)*sig((.11-t)*44.)
    agreement=sig((flank[:,4:5]-.32)*14.)*sig((proof-42.)/9.)
    stage=slow*agreement
    if style=="Reverse":shot=rev
    if style=="Plane":shot=flat
    if style=="Rigid":plume=rigid
    if style=="Lock":bridge=locked
    if style=="NoShot":radial=radial*0.
    if style=="NoCap":cap=cap*0.
    if style=="NoDrift":slow=stage=cap*0.
    if style=="NoAperture":periodic=periodic*0.
    if style=="NoPrior":periodic=radial=slow=stage=cap*0.
    if style=="NoNet":net=particles.mean(1)*0.
    if style=="NoFlank":stage=.5*slow
    if style=="Dephase":p=p.roll(-16,1)
    if style=="Points":p=p.roll(-32,1)
    # Nonconvex transport proposals are normalized by visible motion.
    # Bound steps without using any statistics of target neighbors.
    fit=bound(net/r,net.new_tensor(2.9))
    incident=bound(shot/r,net.new_tensor(32. if sp.size(1)>3 else 4.2))
    column=bound(plume/r,net.new_tensor(2.6))
    k=bound(local/r,net.new_tensor(1.65))
    h=bound(bridge/r,net.new_tensor(1.65))
    direct=(.66+.42*stage)*k+.39*h
    motion=direct*(1.-cap)+(.61*column+.22*direct)*cap
    # A coherent start with abundant agreement can mimic a kernel
    # fit to a rising column. Demand consistency with the across-flank
    # circulation before extrapolating the larger of two amplitudes.
    axial=sig((flank[:,4:5]-.46)*17.)*sig((flank[:,5:6]-.66)*20.)*slow
    if style in ("NoFlank","NoDrift"):axial=axial*0.
    motion=motion+axial*(1.46*k+.16*h-motion)
    drift=torch.maximum(.78*slow,cap)
    drift=torch.maximum(drift,stage)
    # A moving coherent component with a plausible phase is allowed
    # to extrapolate further than a nonpropagating background.
    answer=fit+drift*(motion-fit)
    answer=answer+radial*(incident-answer)
    rule=stack(((1.-radial)*(1.-drift),radial,(1.-radial)*drift))
    return answer,fit,stack((rule,periodic)),p[:,:16]/r,torch.stack((fit,incident,column,k,h),1)


def describe(fields,laws,choice,style):
    net,particles,views,q=fields
    (g,p,cycle,shot,rev,flat,sp,plume,rigid,sc,local,bridge,locked,flank,proof)=laws
    r,s,t,lag,coh,peak,recent,noise,aa,spatial,hot,grad,agree,hor,dis=g.split(1,1)
    proposal,fit,masses,periodic,directions=choice
    # One deterministic metric for all source and target systems.
    # Include scale separation, conditional support, agreement and
    # signal strength. No classifier is trained on the target systems.
    a,b,c,d,e=directions.unbind(1)
    a0=rms(proposal)
    width=rms(((particles-particles.mean(1,keepdim=True))/r[:,None]).flatten(1))
    disagreement=rms(((views-views.mean(1,keepdim=True))/r[:,None]).flatten(1))
    u=proposal.reshape(-1,4,4)
    spread=rms(proposal-proposal.mean(1,keepdim=True))/a0
    base=stack([(.87*t.clamp_min(.0001).log()).clamp(-6.,1.2),lag*1.48,coh*1.6,
                spatial*.85,hot*.54,recent*.48,dis*.56,noise*.55,
                sp[:,:1]*2.2,(sp[:,1:2]/16.).asinh()*.90,sc[:,:1]*.75,
                (sc[:,1:2]/22.).asinh()*.37,(proof/38.).asinh()*.76,
                flank[:,4:6]*.68,flank[:,:4].mean(1,keepdim=True)*1.14])
    if style=="NoGeometry":base=base*0.
    if style=="NoFlank":base=base.clone();base[:,13:]=0.
    if style=="NoNet":width=disagreement=width*0.
    amp=lambda f:torch.asinh(f*3.)
    strong=stack([amp(a0)*1.23,spread*.51,amp(rms(a))*.63,amp(width)*.55,
                  amp(disagreement)*.69,cosine(a,b)*.27,cosine(a,d)*.38,
                  cosine(a,e)*.45,cosine(c,e)*.26,cosine(d,e)*.34,
                  masses[:,:3]*.95])
    if style=="NoSignals":strong=strong*0.
    return stack([base,strong]).clamp(-9.,9.)


def neighbors(ft,library,style,temperature=.70,top=128):
    train,outcome,radius=library
    sq=(ft.square().sum(1,keepdim=True)+train.square().sum(1)[None]-2.*ft@train.T)
    d2,ix=sq.topk(min(len(train),top),largest=False,sorted=True)
    wt=torch.softmax(-.5*d2/temperature**2,1)
    z=outcome[ix]
    if style=="DropNorm":z=torch.cat([z[:,:,:-1],z[:,:,-1:]*0.],2)
    concentration=wt.square().sum(1,keepdim=True)
    return z,wt,radius[ix],d2[:,:1],concentration
