"""Conditional changes of the medium after refitting unknown sources.

For every retained heterogeneous wave candidate reconstruct its hidden
source and speed map from the *exterior only*. The idealized operator is
a numerical prior. Its unknown source and medium live on different
tangent spaces. We keep both and the error due to mesh refinement.

This bank is optional. Use a separate wall clock for each batch, retain
source-only and joint inversion controls, and never require test IDs.
"""
from pathlib import Path
import numpy as np
from . import paths as P, inverse as I, pulse as U, advection as A
B = P.B
N = P.N
BLOCK = 32
STAGES = 2
MAXK = 41


def starts(x,o,mode):
    """Replay the original starting pulses, including their count."""
    info = []
    for flag in (True,False):
        p,sp,cost,ll = I.proposals(x,mode,flag,eps=.12)
        c = (cost[:,:,1:]+.05*np.arange(4)).argmin(2)+2
        info.append((p,sp,c))
    score = o["fit"][:,:,3]+.0015*o["fit"][:,:,4]-.006*o["fit"][:,:,7]
    best = np.argsort(score,axis=1,kind="stable")[:,:STAGES]
    return best,info


def proposed(x,mode,j,t,info,row):
    layer = row[0]==0
    q,sp,c = info[int(not layer)]
    i = int(row[1])
    k = int(row[6])
    if c[j,i]!=k or sp[i]!=row[2]:
        raise ValueError("inconsistent initialization")
    y,e,r,p,nf = I.tune(x,q[j,i,:k],row[2],layer,mode,n=N,steps=P.STEPS)
    # Rounding in a dictionary product can perturb the optimizer path.
    # Save the discrepancy and use the replay's own base response.
    return p,float(np.linalg.norm(y[75:]-row[8:])),float(e-row[3])


def march(p,mode,base,layer,k,n=40):
    u,c,_ = I.latent(p,base,layer,k,n)
    cut = 18 if layer else 13
    m = int(np.ceil(n/20*(1.03 if layer else 1.65)/.52))
    y,_ = U.march(u,c,m,cut,I.plan(mode),False)
    return y


def jacobian(p,mode,base,layer,k,n=40,h=.00003,central=False):
    # Differentiate the entire solve through the boundary treatment.
    # Use a small forward difference and check against central differences.
    w = np.eye(len(p))*h
    u,c,_ = I.latent(p,base,layer,k,n)
    trace,rays = P.responses(u,c,layer,mode)
    y = np.r_[trace,rays[A.CORE]]
    out = np.empty((len(p),91))
    for j,v in enumerate(w):
        q = march(p+v,mode,base,layer,k,n)
        b = march(p-v,mode,base,layer,k,n) if central else y
        out[j] = (q-b)/(h*(2 if central else 1))
    return y,rays,out


def replay(x,o,mode,nfine=80):
    if not x.shape==(len(x),75) or not np.isfinite(x).all():
        raise ValueError("exterior")
    x = np.ascontiguousarray(x,dtype=float)
    rank,info = starts(x,o,mode)
    def blank(*s):
        return np.zeros((*rank.shape,*s))
    origin,delta,jac,latent = blank(91),blank(91),blank(MAXK,91),blank(MAXK)
    error,profile,ids = blank(2),blank(160),blank(2)
    for j,r in enumerate(rank):
        for t,h in enumerate(r):
            row = o["fit"][j,h]
            vector,dist,resid = proposed(x[j],mode,j,t,info,row)
            layer,b,k = row[0]==0,row[2],int(row[6])
            y,rays,m = jacobian(vector,mode,b,layer,k)
            origin[j,t] = y
            delta[j,t] = march(vector,mode,b,layer,k,nfine)-y
            jac[j,t,:len(m)] = m
            latent[j,t,:len(m)] = vector
            error[j,t] = [dist,resid]
            ids[j,t] = [k,len(m)]
            profile[j,t] = rays
    return dict(origin=origin,mesh=delta,jac=jac,latent=latent,
                error=error,rank=rank,path=profile,dims=ids.astype(int))


def source_geometry(r,x,scale=.022,prior=.4,strength=.22):
    """Conditional innovation and response after a source readjustment.

    Input shape is [n,k,unknowns,91]. Divide by the observed norm for
    scale. The priors regularize nearly singular source and speed modes.
    """
    j = r["jac"]
    n,k,d,v = j.shape
    idx = np.arange(d)
    nk = r["dims"][...,0]
    m = r["dims"][...,1]
    source = idx<3*nk[...,None]
    free = (idx<m[...,None])&~source
    sigma = (scale*np.linalg.norm(x,axis=-1)).clip(1.e-9)[:,None,None,None]
    weights = np.where((idx%3)==2,.32,.78)
    j0 = j*(source*weights)[...,None]
    j1 = j*free[...,None]
    t = x[:,None]-r["origin"][...,:75]
    def transpose(a): return a.swapaxes(-2,-1)
    def push(J,b):
        x1,y1 = J[...,:75],J[...,75:]
        gram = x1@transpose(x1)+np.eye(d)*sigma**2
        coef = np.linalg.solve(gram,x1@b)
        return transpose(x1)@coef,transpose(y1)@coef,coef
    extra = np.concatenate([t[...,None],r["mesh"][...,:75,None],transpose(j1[...,:75])],-1)
    obs,res,coef = push(j0,extra)
    signal = t-obs[...,0]
    profiled = r["mesh"][...,:75]-obs[...,1]
    delay = r["mesh"][...,75:]-res[...,1]
    speed = j1-transpose(np.concatenate([obs[...,2:],res[...,2:]],-2))
    # For finite ridge, the least-squares inner product after removal
    # includes the cost of the source. Retain both residual and gain.
    def agreement(a,b):
        denom = (np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)).clip(1.e-15)
        return np.sum(a*b,axis=-1)/denom
    amp = np.sum(profiled*signal,axis=-1)
    beta = amp/((profiled**2).sum(-1)+np.square(sigma[...,0,0]*prior))
    direct = r["origin"][...,75:]
    clean = direct+res[...,0]
    raw = direct+r["mesh"][...,75:]
    dp = -r["latent"]*strength
    pull = np.sum(dp[...,None]*speed,-2)
    s1,s2,w = push(speed,np.stack([signal-pull[...,:75],profiled],-1))
    state = clean+pull[...,75:]+s2[...,0]
    corrected = delay-s2[...,1]
    q = signal-pull[...,:75]-s1[...,0]
    y = profiled-s1[...,1]
    eta = np.sum(q*y,-1)/((y*y).sum(-1)+(sigma[...,0,0]*prior)**2)
    diagnostics = []
    for a,b in ((signal,t),(profiled,r["mesh"][...,:75]),(q,t),(y,profiled),
                (delay,direct),(corrected,delay),(state-clean,direct)):
        diagnostics.append(np.log(.01+np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1).clip(1.e-10)))
    diagnostics.extend([agreement(profiled,signal),agreement(q,y),beta.clip(-4.,4.),eta.clip(-4.,4.)])
    out = dict(origin=direct,refine=raw,source=clean,transport=clean+delay,
               profiled=clean+beta[...,None].clip(-.5,1.5)*delay,speed=state,
               joint=state+corrected,adaptive=state+eta[...,None].clip(-.5,1.5)*corrected)
    return out,np.stack(diagnostics,-1)
