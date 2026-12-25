"""Condition the action-space risk on which *external* physics are plausible.

The evidence is obtained without comparing any test pair. The memory
estimates a joint spectral model for each source law and each half of
its clock distribution. The posterior over these laws is a coordinate
on the space of observable histories. Hellinger distance distinguishes
sharp but contradictory clock evidence without exploding for rare laws.
"""
import torch
from . import family, covariance
from escape30.laws import rms,cosine,bound


def prepare(support,sizes=family.FULL):
    return family.build(*support,sizes)


def read(x,bank):
    results=family.collect(x,bank)
    desc,_,_=covariance.signature(x,bank[0])
    values=results[:,:64]
    diagnostics=results[:,64:73]
    weights=results[:,73:]
    assert weights.size(1)==len(bank[1])
    # Decompose uncertainty between generators and between clocks
    # under the same generator. Both are dimensionless descriptors.
    marginal=weights.unflatten(1,(-1,2)).sum(2)
    sharp=marginal.square().sum(1,keepdim=True)
    overlap=1.-sharp
    clock=sharp-weights.square().sum(1,keepdim=True)
    hidden=diagnostics[:,1:2].clamp(0.,1.)*diagnostics[:,2:3].clamp(0.,1.)
    state=torch.cat((overlap,clock,hidden),1)
    return torch.cat((values,diagnostics,state,desc,marginal.sqrt(),weights.sqrt()),1)


def split(t):
    vals,diag,state,profile=t[:,:64],t[:,64:73],t[:,73:76],t[:,76:95]
    assert (t.size(1)-95)%3==0
    n=(t.size(1)-95)//3
    return vals,diag,state,profile,t[:,95:95+n],t[:,95+n:]


def geometry(t,net,r,style,scale=1.):
    vals,diag,state,profile,mechanism,clock=split(t)
    model=bound(vals[:,:16]/r,r.new_tensor(5.))
    if style=="Projection":model=bound(vals[:,48:64]/r,r.new_tensor(5.))
    if style=="Changes":model=bound(vals[:,32:48]/r,r.new_tensor(5.))
    if style in ("NoFlow","OnlyNet","NoAtlas"):model=0.*model
    # Support of the inferred map and alignment with independently
    # estimated actions. Keep evidence separate from action magnitude.
    sim=torch.cat((diag[:,4:5],diag[:,:3],state,
             (diag[:,7:9]/4.).asinh(),cosine(model,net),
             (2.*rms(model)).asinh()),1)
    if style=="NoConsensus":sim=sim*0.
    if style=="NoClock":clock=clock*0.
    if style=="NoFamily":clock=clock*0.;mechanism=mechanism*0.
    if style=="NoProfile":profile=profile*0.
    if style=="OnlyFamily":sim=sim*0.;profile=profile*0.
    quality=torch.cat([.58*sim,.41*profile,1.65*mechanism,.78*clock],1)
    if style in ("NoDynamics","OnlyNet","OldFrame","Uncoupled","ProfileMetric"):
        quality=quality*0.
    return model,quality*scale
