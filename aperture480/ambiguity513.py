"""Push a local profile metric into the image, without any test targets.

For a record the tangent directions are J B L^{-T} where LL^T is the
restricted regularized Gauss-Newton metric and B lifts the parameters.
We measure displacement of a signed, linearized ridge reconstruction.
The result is a local model sensitivity, not a posterior confidence bound.
"""
import math
import torch
from torch.nn import functional as F
from spectral import real
from reliability import transform
from profile_calibration import decision,apply

def directions(model,y,dt,dg,mode,n=12):
    metric,basis=model.one(y,dt,dg,mode,(1.,1.),'gn',geometry=True)
    nparam=metric.shape[-1]
    L,fail=torch.linalg.cholesky_ex(metric)
    if fail.any():
        # A negative pivot from cancellation must never silently corrupt a map.
        hi=metric.diagonal(dim1=1,dim2=2).amax(1)
        metric.diagonal(dim1=1,dim2=2).add_((fail>0)[:,None]*(hi*.00002+.1)[:,None])
        L=torch.linalg.cholesky(metric)
    J=torch.linalg.solve_triangular(L,basis.T[None].expand(len(y),-1,-1),upper=False)
    diag=J.square().sum(1).view(-1,32,2)
    if nparam<=n:return F.pad(J,(0,0,0,n-nparam)),diag
    # Common zero-mean Rademacher sketch across all observations. Fix this
    # realization and the method before evaluating any test waveforms.
    rng=torch.Generator(device=y.device).manual_seed(57199+nparam)
    r=torch.randint(2,(n,nparam),device=y.device,generator=rng).float()
    return ((2.*r-1.)/math.sqrt(n))@J,diag

def propagated(op,corrected,sketch):
    d=sketch.reshape(len(sketch),sketch.shape[1],32,2)
    omega=torch.arange(corrected.size(-1),device=d.device)*(2j*math.pi/2030.)
    delta=corrected[:,None]*(d[:,:,:,0,None]*omega-d[:,:,:,1,None])
    shift=(real(delta.flatten(0,1))*op.w)@op.P
    return shift.view(len(sketch),sketch.shape[1],256,256)

def contrast(H):
    """Square-root image variance, first and fourth pixel differences."""
    out=[H.square().sum(1)]
    for step in (1,4):
        dx=H[:,:,:,step:]-H[:,:,:,:-step]
        dy=H[:,:,step:]-H[:,:,:-step]
        a=F.pad(dx.square().sum(1),(0,step,0,0))
        b=F.pad(dy.square().sum(1),(0,0,0,step))
        out.append(.25*(a+b))
    return torch.stack(out,1).sqrt()

def geometry(op,model,y,est,weights,n=12):
    # For the identity component there is no fitted field. Uncertainty in
    # component assignment is accounted for by the between-component term.
    vals=[]
    means=[]
    noise=[]
    for k,mode in enumerate(('identity','piece','slow','free')):
        dt,dg=est[:,k].unbind(-1)
        z=transform(y,-dt,-dg)
        means.append((op.data(z)@op.P).view(-1,1,256,256))
        if k:
            s,var=directions(model,y,dt,dg,mode,n)
            H=propagated(op,z,s)
            vals.append(contrast(H).square()*weights[:,k,None,None,None])
            noise.append(var*weights[:,k,None,None])
    mu=torch.cat(means,dim=1)
    q=weights[:,:,None,None]
    signed=mu-(mu*q).sum(1,keepdim=True)
    spread=contrast(q.sqrt()*signed)
    within=sum(vals).sqrt()
    return within,spread,sum(noise),mu

def history(op,z,depth=12):
    v=op.data(z)
    start=v@op.P
    parts=[start]
    for it,s in op.iteration(v,(4,depth),.015):
        parts.append(s)
    end=parts[-1]
    residual=op.update(end,v)-end
    return torch.stack(parts+[residual],1).view(len(z),4,256,256)

def unpack(profile,y,coeff=None):
    est,cost=profile.evidence(y) if coeff is None else coeff
    scores=decision(cost,est,profile.penalty)
    selected,dt,dg,w=apply(y,est,scores,.2)
    flexible=transform(y,*(-est[:,3]).unbind(-1))
    return selected,flexible,est,cost,w

def fields(op,profile,y,coeff=None,n=12):
    corr,free,est,cost,w=unpack(profile,y,coeff)
    hist=history(op,corr)
    dins,dout,var,mu=geometry(op,profile.mods[-1],y,est,w,n)
    freq=torch.arange(y.shape[2],device=y.device)*(2.*math.pi/2030.)
    # A coherence attenuation for a locally Gaussian delay. Used as a feature.
    atten=(-.5*var[:,:,0,None]*freq.square()).exp()
    delta=((real(corr*(atten-1.))*op.w)@op.P).view(-1,1,256,256)
    # Competing independent hypotheses provide the same four signed inverses.
    common=torch.cat([mu,delta],1)
    risks=torch.cat([dins,dout],1)
    return dict(profile=hist,untouched=history(op,y),free=history(op,free),
                common=common,risks=risks),dict(est=est,cost=cost,weights=w,var=var)
