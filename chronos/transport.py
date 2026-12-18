"""Forecast conditional on a single exterior trace and source response operators.

A bank of positive definite space-time laws defines linear continuations.
Test adaptation uses segregated history and edge innovations, without any
interior samples. A conditional ridge operator shares corrections between
traces according to their field values and innovation signatures.
"""
from functools import lru_cache
import time

import numpy as np

from .panel import GRID, CENTER, indices, harmonic


def _laws(multi):
    # Spatial scales in cells, velocities in cells per observed interval.
    for lx,ly in [(1,1),(3,3),(7,7),(16,16),(2,10),(10,2)]:
        yield lx,ly,0.,0.,.997,0.
        if multi:
            for decay,freq in [(.20,0.),(.81,0.),(.90,1.2),(.90,2.4)]:
                yield lx,ly,0.,0.,decay,freq
    if multi:
        for i,j in [(1,0),(-1,0),(0,1),(0,-1)]:
            for speed in (1.5,4.):
                yield 4.,4.,i*speed,j*speed,.96,0.


def _cov(obs, dst, law):
    lx,ly,u,v,rho,w = law
    dt,dx,dy = (obs[:,None]-dst).transpose(2,0,1)
    r = np.sqrt(((dx-u*dt)/lx)**2+((dy-v*dt)/ly)**2)*np.sqrt(3.)
    return (1+r)*np.exp(-r)*rho**np.abs(dt)*np.cos(w*dt)


def _map(k, c):
    # Ordinary kriging. Unknown constant offset is integrated out.
    inv = np.linalg.inv(k)
    weight = inv.sum(0)
    z = inv@c
    m = z+np.outer(weight,1-z.sum(0))/weight.sum()
    var = 1-(z*c).sum(0)+(1-z.sum(0))**2/weight.sum()
    return m, np.maximum(var,1.e-5)


@lru_cache(None)
def _bank(layout):
    ids = indices(layout)
    s = GRID[ids]
    n = len(s)
    t = 3 if layout=="three" else 1
    obs = np.column_stack((np.repeat(np.arange(1-t,1),n),np.tile(s,(t,1))))
    # No PDE name, coefficient, actual time step or horizon is supplied.
    # The unknown lead is marginalized over two and three sensor intervals.
    target = np.vstack([np.column_stack((np.full(100,h),GRID[CENTER]))
                        for h in ([2,3] if t>1 else [0])])
    sectors = (s[:,0]>=10)*2+(s[:,1]>=10)
    blocks = [(np.flatnonzero(np.tile(sectors!=i,t)),
               np.flatnonzero(sectors==i)) for i in range(4)]
    if t>1:
        blocks += [(np.arange(2*n),np.arange(n))]
    laws = list(_laws(t>1))
    forecasts, replays, variances, precision = [], [], [], []
    parts = []
    for law in laws:
        k = _cov(obs,obs,law)+np.eye(t*n)*.05
        c = _cov(obs,target,law).reshape(t*n,-1,100).mean(1)
        forecasts.append(_map(k,c)[0])
        iv = np.linalg.inv(k)
        precision.append(iv-np.outer(iv.sum(1),iv.sum(0))/iv.sum())
        replay = np.zeros((t*n, n*(1+(t>1))))
        variance = np.zeros(replay.shape[1])
        sub = []
        for i,(train,test) in enumerate(blocks):
            dest = test+(t-1)*n
            col = test+(n if i==4 else 0)
            m,v = _map(k[train][:,train],k[train][:,dest])
            # A fold-specific covariance of the residual about the GLS mean.
            ivf = np.linalg.inv(k[train][:,train])
            pr = ivf-np.outer(ivf.sum(1),ivf.sum(0))/ivf.sum()
            pr = .9*pr+.1*(np.eye(len(train))-1./len(train))
            sub.append(pr/(len(train)-1))
            replay[np.ix_(train,col)] = m
            variance[col] = v+.05
        parts.append(sub)
        replays.append(replay)
        variances.append(variance)
    folds = [(train,test+(n if i==4 else 0),np.stack([p[i] for p in parts]))
             for i,(train,test) in enumerate(blocks)]
    return tuple(np.stack(z) for z in (forecasts,replays,variances,precision))+(folds,)


def evidence(layout,x):
    f,r,v,p,folds = _bank(layout)
    n = len(indices(layout))
    raw = x.reshape(len(x),x.shape[1],400)[:,:,indices(layout)].astype(float)
    z = raw.reshape(len(raw),-1)
    truth = np.tile(raw[:,-1],(1,1+(layout=="three")))
    resid = (z@r).transpose(1,0,2)-truth[:,None]
    energy = np.einsum("mij,ij->im",z@p,z)/(z.shape[1]-1)
    # Offset cancels in each residual and in each projected precision.
    # A common change of units cancels in Gaussian score differences.
    scale = np.empty_like(resid)
    for train, col, prec in folds:
        keep = z[:,train]
        sigma = np.einsum("mij,ij->im",keep@prec,keep)
        scale[:,:,col] = np.maximum(sigma[...,None],1.e-10)*v[:,col]
    # Pseudo-score combines sector and temporal leave-out equally.
    score = .5*(np.log(scale)+resid**2/scale).reshape(len(z),len(f),-1,n).mean(-1)
    loss = score.mean(-1)
    w = np.exp(-5.*np.clip(loss-loss.min(1,keepdims=True),0,30))
    w /= w.sum(1,keepdims=True)
    pred = np.einsum("im,mij->ij",w,z@f)
    # Use an even gating map and signed spatial features.
    signature = np.concatenate([loss-loss.mean(1,keepdims=True),
                                np.log(.1+energy), score.reshape(len(z),-1)],axis=1)
    return pred, signature, z, w


def _gram(sig, z, train, local):
    scale = np.maximum(sig[:train].std(0),.10)
    q = np.clip((sig-sig[:train].mean(0))/scale,-4,4)
    q /= np.sqrt(q.shape[1])
    features = np.column_stack((np.ones(len(z))*.2, z/np.sqrt(z.shape[1])))
    g = features@features[:train].T
    if local:
        a = (q*q).sum(1)
        d = np.maximum(a[:,None]+a[None,:train]-2*q@q[:train].T,0.)
        g *= .1+.9*np.exp(-.65*d)
    return g


def predict(layout,x,y,vx,vy,q,skip=True):
    start = time.perf_counter()
    n,b = len(x), len(x)+len(vx)
    gp,sig,z,w = evidence(layout,np.concatenate((x,vx,q)))
    anchor = gp if skip else np.zeros_like(gp)
    h = z[:,-len(indices(layout)):]@harmonic(layout)
    pred = {"Mean":np.zeros_like(h[b:]), "Harmonic":h[b:] if skip else np.zeros_like(h[b:]),
            "Replay":anchor[b:]}
    if skip:
        pred["Matern"] = z[b:]@_bank(layout)[0][10 if layout=="three" else 2]
    else:
        # The response has different units. Calibrate each descriptor
        # with a supervised response map on the same source training set.
        feats = dict(Mean=np.ones((len(z),1)), Harmonic=h, Replay=gp,
                     Matern=z@_bank(layout)[0][10 if layout=="three" else 2])
        for arm,phi in feats.items():
            pred[arm] = phi[b:]@np.linalg.solve(phi[:n].T@phi[:n]+np.eye(phi.shape[1]),
                                                phi[:n].T@y)
    shared = time.perf_counter()-start
    meta = {a:dict(seconds=shared) for a in pred}
    for local,name in ((True,"Transfer"),(False,"Global"),(True,"Pooled"),(True,"NoPrior")):
        s = time.perf_counter()
        base = np.zeros_like(anchor) if name=="NoPrior" else anchor
        # Choose on both directions of source-family transfer. No target
        # validation. RBv is supervised in-domain, so use its own validation.
        pairs = [(np.arange(n),np.arange(n,b))]
        if skip and name!="Pooled":
            train = np.split(np.arange(n),2)
            val = np.split(np.arange(n,b),2)
            pairs = [(train[0],val[1]),(train[1],val[0])]
        grams = []
        for tr,ev in pairs+[(np.arange(n),np.arange(b,len(z)))]:
            ids = np.r_[tr,ev]
            g = _gram(sig[ids],z[ids],len(tr),local)
            grams.append((g,tr,ev))
        trials,outputs = [],[]
        for reg in (.1,1.,10.,100.):
            fits = []
            for g,tr,ev in grams:
                smoother = np.linalg.solve(g[:len(tr)]+np.eye(len(tr))*reg,g[len(tr):].T).T
                fits.append(smoother@(y[tr]-base[tr]))
            for alpha in ((.5,1.) if skip else (.85,1.)):
                if skip and name!="NoPrior" and reg==100. and alpha==.5:
                    alpha = 0.
                losses = []
                for (_,tr,ev),fit in zip(grams[:-1],fits):
                    error = base[ev]+alpha*fit-vy[ev-n]
                    loss = np.sqrt((error**2).mean(1)).mean()
                    reference = np.sqrt((vy[ev-n]**2).mean(1)).mean()
                    losses.append(float(loss/max(reference,1.e-8)))
                trials.append(dict(reg=reg,gain=alpha,val=float(np.mean(losses)),folds=losses))
                outputs.append(base[b:]+alpha*fits[-1])
        choice = int(np.argmin([a["val"] for a in trials]))
        pred[name] = outputs[choice]
        meta[name] = dict(seconds=shared+time.perf_counter()-s,choice=trials[choice],
                          trials=trials,entropy=float((-w[b:]*np.log(w[b:])).sum(1).mean()))
    return pred,meta
