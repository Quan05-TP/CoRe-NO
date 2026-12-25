"""Mechanism forecasts and invariant evidence from a single observation row.

Calibration and query vectors have the same format. No outcome is an
argument of any function in this module. Use exact observed coordinates
for all four orientations and evaluate derivative models on differences
between adjacent times. Flank diagnostics use held-out exterior locations.
"""
import math
import torch
import numpy as np
from . import aperture,fronts,current,spectrum,refine,joint
from inverse29 import physics,bridges,stage
from transport28 import robust


def rms(x):
    return x.square().mean(-1,keepdim=True).clamp_min(1.e-40).sqrt()


def cosine(a,b):
    return ((a/rms(a))*(b/rms(b))).mean(-1,keepdim=True)


def bound(y,r):
    return y*(r/rms(y)).clamp_max(1.)


def logp(x,q,d):
    n=x.shape[1]-1
    z=x.double()-x.double().mean(1,keepdim=True)
    val=((z@q).view(len(x),-1,n+1)*z[:,None]).sum(2)
    return -.5*(d+n*(val/n).clamp_min(1.e-40).log())


def filterbank(mode,device):
    cases=[aperture.periodic(mode,**settings)
           for settings in ({},{"epoch":None},{"point":True},{"reverse":True})]
    site=physics.geometry(mode)
    eye=np.eye(75)
    rows=[q[:75,:75]+1.e-12*eye for q in cases]
    rows.extend(c[:,:75]+.001*eye for _,c in physics.nuisance(site))
    mask=np.flatnonzero(site[:75,2]<0)
    def fit(a):
        obs,ds=zip(*(aperture.contrast(k,0.)for k in a))
        return torch.tensor(np.hstack(obs),device=device),torch.tensor(np.asarray(ds),device=device)
    allcases=fit(rows)
    past=fit([z[mask[:,None],mask] for z in rows])
    q,l,W,cov=aperture.solver(cases[0])
    assert np.linalg.eigvalsh(cov).min()>-1.e-9
    W=torch.tensor(np.hstack([aperture.solver(k)[2]for k in cases]),device=device)
    return (allcases,past,torch.as_tensor(mask,device=device),W)


def acoustic(x,bank):
    now,prev,ix,W=bank
    h=x.double()-x.double().mean(1,keepdim=True)
    def scan(v,pack):
        scores=.55*logp(v,*pack)
        null=scores[:,4:].logsumexp(1,keepdim=True)-math.log(scores.size(1)-4)
        return scores[:,:4]-null
    a=scan(h,now)
    b=scan(h.index_select(1,ix),prev)
    e=logp(h,*now)[:,:1]
    diffuse=-37.*(h.square().sum(1,keepdim=True)/74.).clamp_min(1.e-40).log()
    s=(h@now[0][:,:300]).reshape(len(h),4,75)
    radius=((s*h[:,None]).sum(2)/74.).clamp_min(0.).sqrt()
    return (h@W),torch.cat([a,a-b,e-diffuse,radius],1)


def local(mode,device):
    # Source-specific matching is learned on decisions elsewhere.
    # The pressure aperture is an explicit generator-informed control.
    site,g=physics.graph(mode)
    n=len(g)
    mask=np.argmax(np.concatenate([site[:n,:2]-9.5,9.5-site[:n,:2]],1),1)
    step=site[:n,2]
    return (torch.tensor(g.T,device=device),stage.lag(mode,device),
            torch.tensor(np.eye(4)[mask],device=device),
            torch.as_tensor(np.flatnonzero(step==0),device=device))


def kinematics(x,geometry):
    g,t,s,j=geometry
    a=x.double()-x.double().mean(1,keepdim=True)
    v=a@g
    f,h=a@t
    rate=rms(v)
    scale=rms(a)
    current=v.index_select(1,j)
    lateral=s/s.sum(0)
    spread=(v.square()@lateral).clamp_min(1.e-40).sqrt()
    group=v@lateral
    lag=cosine(f,h)
    # Axis-agnostic contrasts. Low time variation can coexist with
    # locally fast motion. Changes may be concentrated on one side.
    coherence=(group.abs()/spread).mean(1,keepdim=True)
    edge=(spread.amax(1,keepdim=True)/rate)
    recent=rms(current)/rate
    noise=rms(f-h)/rate
    across=rms(a[:,:8]-a[:,8:16])/scale
    # Opposite-flank similarity of the stationary field and of its
    # local perturbations at corresponding stations.
    z=a[:,40:56].view(len(a),2,8)
    u=(a[:,40:56]-a[:,56:72]).view(len(a),2,8)
    T=lambda v:v-v.mean(-1,keepdim=True)
    spatial=rms(T(z)).mean(1)/scale
    hot=(z.mean(2)[:,0:1]-z.mean(2)[:,1:2]).abs()/scale
    gradient=cosine(T(z[:,0]),T(z[:,1]))
    change=cosine(u[:,0],u[:,1])
    horizontal=rms(T(u)).mean(1)/rate
    direction=rms(v-v.mean(1,keepdim=True))/rate
    return torch.cat([rate,scale,rate/scale,lag,coherence,edge,recent,noise,across,
                      spatial,hot,gradient,change,horizontal,direction],1)


def make(mode,device,samples=(131072,65536),cheap=False):
    bank=dict(frames=filterbank(mode,device),geo=local(mode,device),
              pulse=fronts.init(mode,samples[0],device),
              grid=refine.grid(mode,device),
              spectrum=spectrum.init(mode,samples[0],device),
              cloud=current.init(mode,samples[1],device),
              stratified=joint.init(mode,samples[1],device),
              edges=robust.OnEdges(mode).to(device),
              branch=bridges.build(mode,device))
    if not cheap:
        bank.update(flat=fronts.init(mode,samples[0],device,True),
                    rigid=current.init(mode,samples[1],device,"Rigid"),
                    locked=bridges.build(mode,device,True))
    return bank


def predict(x,bank):
    ge=kinematics(x,bank["geo"])
    per,wave=acoustic(x,bank["frames"])
    shot,reverse,sp=fronts.posterior(x,bank["pulse"])
    band,flipped,score=fronts.posterior(x,bank["spectrum"],.32)
    flow,sc=current.posterior(x,bank["cloud"],.79)
    profile,diag2=joint.posterior(x,bank['stratified'],(.38,))
    thermal=torch.cat((sc[:,:3],profile[:,0],diag2),1)
    local,angle,signal=bank["edges"](x.double())
    spatial,drift=bridges.estimate(x,bank["branch"])
    if "flat" in bank:
        flat,_,_=fronts.posterior(x,bank["flat"])
        rigid,_=current.posterior(x,bank["rigid"],.79)
        locked,_=bridges.estimate(x,bank["locked"])
    else:
        flat,rigid,locked=shot,flow,spatial
    more,opposite,diag=refine.refine(x,bank["spectrum"],bank["grid"],score,ge,band,flipped)
    extra=torch.cat([sp[:,:3],score[:,:3],band,flipped,more,opposite,diag],1)
    return (ge,per,wave,shot,reverse,flat,extra,flow,rigid,thermal,
            local,spatial,locked,drift,signal)


def context(x,bank,batch=96):
    return tuple(torch.cat(c,0)for c in zip(*(predict(a,bank)for a in x.split(batch))))


def cache(x,bank,batch=96):
    # Staging the components limits the local pilot's peak memory.
    values=context(x,bank,batch)
    assert all(torch.isfinite(t).all()for t in values)
    return {str(j):v.cpu().numpy()for j,v in enumerate(values)}
