"""Map uncertainty in the hidden trajectories to actionable response modes.

Given paths r_i, a reference b, and an orthogonal decomposition P_g,
a decoder emits one multiplier per path and group. The multiplier is
linear in contextual features shared by candidate index, and can be
negative when fitting against the other explanations.

For a reference action a0 and contextual trial directions D(X), solve

 min_theta E[ ||a0(X) + D(X) theta - Y||_2 ] + lambda ||theta||^2 / 2 .

The cross moments D^T(Y-a0) are estimable by replication from a simulator.
No fit is performed on a test batch. The normal equations here are on
function coefficients, not latent physical parameters.
"""
from pathlib import Path
import numpy as np
from . import harmonic as H, advection as A
B = H.B


def baseline(h):
    y = h["field"]
    w = h["weight"]
    a = (w[...,None,None]*y).sum(1)
    b = h["anchor"]
    return a,b


def features(h,mode,arm):
    # The feature map is symmetric in the candidate set.
    y = h["field"]
    n,k,p = y.shape[:3]
    w = h["weight"]
    # Compare transport and observed fit with a shared candidate head.
    groups = [h["evidence"]]
    if arm not in ("Residual","Weight","ModalOnly"):
        groups += [h["alignment"]]
    if arm not in ("Residual","Weight","ModalOnly","NoTransit","TraceOnly"):
        groups += [h["transport"]]
    if arm=="Weight":
        groups = [w[...,None]]
    obs = np.concatenate(groups,-1)
    if arm in ("NoModes","TraceOnly","Weight"):
        g = np.zeros((n,k,p,0))
    else:
        g = h["modal"]
    a,b = baseline(h)
    c = np.sqrt((a*a).mean(2)+(b*b).mean(2)+1.e-16)
    # Disagreement is oriented. It has a different effect on agreement
    # of the mean, response gradients and fine texture.
    def rms(f):
        return np.sqrt(np.mean(f*f,-1))
    z = np.stack([np.log(.004+c/rms(a.sum(1))[:,None].clip(1.e-10)),
                  rms(a)/c,rms(b)/c,H.direction(a,b),
                  np.log(.01+np.sqrt(np.mean(rms(y-a[:,None])**2,axis=1))/c),
                  np.log(.01+rms(a-b)/c)],-1)
    return obs,g,z


def statistics(f):
    return [(v.reshape(-1,v.shape[-1]).mean(0),v.reshape(-1,v.shape[-1]).std(0).clip(.04))
            if v.size else (np.zeros(0),np.ones(0)) for v in f]


def design(h,mode,arm,stats=None,blend=.8):
    raw = features(h,mode,arm)
    if stats is None:
        stats = statistics(raw)
    obs,g,z = [((a-b)/s).clip(-3.,3.) for a,(b,s) in zip(raw,stats)]
    y,w = h["field"],h["weight"]
    n,k,p = y.shape[:3]
    a,b = baseline(h)
    mu = blend*a+(1.-blend)*b
    if arm=="Weight":
        # Baseline against simply adjusting the amount of inverse signal.
        return mu.sum(1),np.stack([a.sum(1),b.sum(1)],-1),stats
    cols = [a.transpose(0,2,1),b.transpose(0,2,1)]
    if arm=="Fixed":
        return mu.sum(1),np.concatenate(cols,-1),stats
    # Adapt along directions that do not vanish by averaging first.
    # Decompose candidate disagreement around the conditional signal.
    u = (y-a[:,None])*(.55*w+.45/k)[...,None,None]
    obs = obs/np.sqrt(max(16,obs.shape[-1]))*2.
    common = np.einsum("nkpt,nkf->ntf",u,obs,optimize=True)
    joint = np.einsum("nkpt,nkpf->ntf",u,g,optimize=True)
    lev = (w[:,:,None]*obs).sum(1)
    cond = [
        a.sum(1)[:,:,None]*lev[:,None,:],
        b.sum(1)[:,:,None]*lev[:,None,:],
        np.einsum("npt,npf->ntf",a,z),
        np.einsum("npt,npf->ntf",b,z),
        np.einsum("npt,npf->ntf",a,(w[:,:,None,None]*g).sum(1))]
    if arm=="ModalOnly":
        common = common[:,:,:0]
    if arm=="NoPower":
        cond = []
    return mu.sum(1),np.concatenate(cols+[common,joint]+cond,-1),stats


def optimize(base,directions,y,ridge=.03,rounds=6,relative=.5):
    n,t,k = directions.shape
    # Spatial RMS of the central response supplies the training scale.
    # At inference all coefficients are frozen.
    amp = B.rms(y)
    scale = np.maximum(amp,.08*np.median(amp)+1.e-12)
    weight = (scale/scale.mean()).clip(.08,12.)**(-relative)
    a = directions.reshape(-1,k)
    b = (y-base).reshape(-1)
    target = (y-base)
    theta = np.zeros(k)
    res = target.copy()
    for i in range(rounds):
        errors = np.sqrt((res*res).mean(1)+(.055*scale)**2)
        w = weight/errors
        w = np.sqrt(np.repeat(w/w.mean(),t))
        aw = a*w[:,None]
        bw = b*w
        gram = aw.T@aw
        beta = aw.T@bw
        penalty = ridge*(amp@amp)*t
        gram[np.diag_indices(k)] += max(float(penalty),1.e-16)
        theta = np.linalg.solve(gram,beta)
        res = target-(a@theta).reshape(n,t)
    return theta


def fit(h,y,mode,arm="All",ridge=.03,rounds=6,relative=.5,blend=.8):
    b,v,s = design(h,mode,arm,blend=blend)
    theta = optimize(b,v,y,ridge,rounds,relative)
    return mode,arm,s,theta,blend


def predict(model,h):
    mode,arm,stats,theta,blend = model
    b,v,_ = design(h,mode,arm,stats,blend)
    return b+v@theta


def example(root,mode,name,count):
    from . import paths as P
    x,z,ids = P.sample(root,mode,name,count)
    record = P.read(root/"paths"/mode/name,x)
    return H.describe(x,record,mode),z[:,A.CORE],ids


def trial(root,mode,limit,arms,ridges,fold="dev",which=384):
    h,y,i = example(root,mode,"fit",limit)
    d,t,j = example(root,mode,fold,which)
    a,b = baseline(d)
    f = (.8*a+.2*b).sum(1)
    def row(name,reg,y):
        def gain(sel):return B.status(t[sel],y[sel])["gain"]
        print(mode,name,reg,*np.round([gain(slice(None)),gain(slice(0,None,2)),
                                       gain(slice(1,None,2))],3),flush=True)
    row("base",0,f)
    for arm in arms:
        for reg in ridges:
            model = fit(h,y,mode,arm,ridge=reg)
            z = predict(model,d)
            row(arm,reg,z)


if __name__=="__main__":
    import sys
    for mode in B.MODES:
        trial(Path(sys.argv[1]),mode,int(sys.argv[2]),sys.argv[3:],[.003,.01,.03,.1])
