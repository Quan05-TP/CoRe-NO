"""CPU controls for two future fields from five frames of 15 sensors.

Only source validation trajectories select hyperparameters. All methods get
the same standardized observations. If threadpoolctl is unavailable, launch
with OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1.
"""
from __future__ import annotations

from contextlib import nullcontext
from itertools import product
import time

import numpy as np

from chronos import kernel
from chronos.panel import CENTER, GRID


ARMS = ("Mean","HistoryMean","Harmonic","Ridge","KRR","AKR","GP","DMD")


def _sites(mask):
    mask = np.asarray(mask)
    if mask.dtype.kind != "b" or mask.shape not in ((20,20),(400,)) or mask.sum()!=15:
        raise ValueError("expected a boolean mask for 15 of 400 sites")
    if mask.reshape(-1)[CENTER].any():
        raise ValueError("interior observations are forbidden")
    return np.flatnonzero(mask)


def _pack(x, ids):
    x = np.asarray(x)
    if x.ndim!=4 or x.shape[1:]!=(5,20,20) or not len(x):
        raise ValueError("expected observations of shape [N,5,20,20]")
    z = x.reshape(len(x),5,400)[:,:,ids].astype(float)
    if not np.isfinite(z).all():
        raise ValueError("non-finite exterior observation")
    return z


def _target(y,n):
    y = np.asarray(y,dtype=float)
    if y.shape!=(n,2,100) or not np.isfinite(y).all():
        raise ValueError("expected finite responses of shape [N,2,100]")
    return y


def _harmonic(ids):
    free = np.setdiff1d(np.arange(400),ids)
    adj = (np.abs(GRID[:,None]-GRID).sum(-1)==1).astype(float)
    lap = np.diag(adj.sum(1))-adj
    h = np.linalg.solve(lap[np.ix_(free,free)],adj[np.ix_(free,ids)])
    return h[np.searchsorted(free,CENTER)].T


def _gp(ids, space, duration, nugget):
    """Zero-mean space-time Matérn 3/2 posterior on the normalized trace."""
    def coords(sites, frames):
        xy = np.tile(GRID[sites],(len(frames),1))/space
        return np.column_stack((xy,np.repeat(frames,len(sites))/duration))
    x = coords(ids,np.arange(-4,1))
    q = coords(CENTER,[1,2])
    def cov(a,b):
        r = np.sqrt(3.*kernel._distance(a,b))
        return (1.+r)*np.exp(-r)
    weights = np.linalg.solve(cov(x,x)+nugget*np.eye(len(x)),cov(x,q))
    return lambda z:(z.reshape(len(z),-1)@weights).reshape(len(z),2,100)


def _linear(x,y,reg):
    """Regularized linear operator with a dimensionless ridge penalty."""
    m, b = x.mean(0), y.mean(0)
    x = x-m
    gram = x.T@x
    penalty = reg*max(float(np.trace(gram)/len(gram)),1.e-12)
    beta = np.linalg.solve(gram+penalty*np.eye(len(gram)), x.T@(y-b))
    return lambda z:b+(z-m)@beta


def _dmd(x,y,h,delay,reg,decoder):
    """Affine delay-coordinate DMD of the source sensors, rolled forward twice.

    Each adjacent pair lies within one source trajectory. Only the new sensor
    slice is fitted. Older lag coordinates shift exactly. The decoder is
    shared across leads and receives only the forecast sensor state.
    """
    past = np.concatenate([x[:,j-delay:j].reshape(len(x),-1) for j in range(delay,5)])
    future = np.concatenate([x[:,j] for j in range(delay,5)])
    advance = _linear(past,future,reg)
    def forecast(z):
        v = z[:,-delay:].reshape(len(z),-1)
        a = advance(v)
        b = advance(np.concatenate((v[:,15:],a),axis=1))
        return np.stack((a,b),axis=1)
    if decoder=="harmonic":
        return lambda z:forecast(z)@h
    learn = _linear(forecast(x).reshape(-1,15),y.reshape(-1,100),.1)
    return lambda z:learn(forecast(z))


def _features(z,ids,adaptive):
    full = z.reshape(len(z),-1)
    if not adaptive:
        return (full,)
    weights = np.exp(-kernel._distance(GRID[ids],GRID[ids])/12.)
    weights /= weights.sum(1,keepdims=True)
    now = z[:,-1]
    detail = now-now@weights.T
    delta = np.diff(z,axis=1)
    temporal = np.hstack((now,2*delta[:,-1],delta[:,-1]-delta[:,-2]))
    trend = np.hstack((detail,delta.reshape(len(z),-1)))
    return full,now,temporal,trend


def _kernel_model(models,specs,x,y,h,ids,residual,reg,adaptive):
    # Share kernel/filter weights over leads. Apply each spatial filter to
    # the two 10x10 grids independently, without smoothing across the seam.
    target = y-(x[:,-1:]@h) if residual else y
    mixing = None
    if adaptive:
        basis,filters = kernel._spatial()
        target = target@basis
    target = target.reshape(len(y),-1)
    proj = [m.project(target) for m in models]
    if adaptive:
        loo = np.stack([m.loo(p,reg,target) for m,p in zip(models,proj)])
        filters = np.tile(filters,(1,2))
        weights = kernel._mix(loo,target,filters)
        coeff = weights@filters
        mixing = weights.tolist()
    else:
        coeff = [1.]
    def infer(z):
        v = _features(z,ids,adaptive)
        pred = sum(m.predict(m.query(v[i]),p,reg)*c
                   for m,(i,_,_),p,c in zip(models,specs,proj,coeff))
        pred = pred.reshape(len(z),2,100)
        if adaptive:
            pred = pred@basis.T
        if residual:
            pred += z[:,-1:]@h
        return pred
    return infer,mixing


def _candidates(arm,x,y,ids):
    if arm=="Mean":
        yield dict(window=1), lambda z:np.zeros((len(z),2,100)), None
        return
    if arm=="HistoryMean":
        yield dict(window=5), lambda z:np.broadcast_to(
            z.mean((1,2))[:,None,None],(len(z),2,100)), None
        return
    if arm=="GP":
        for s,t,n in product((2.5,6.5),(.8,4.),(.001,.15)):
            yield dict(space=s,duration=t,nugget=n), _gp(ids,s,t,n), None
        return
    h = _harmonic(ids)
    if arm=="Harmonic":
        yield dict(window=1), lambda z:np.repeat(z[:,-1:]@h,2,axis=1), None
        return
    if arm=="DMD":
        for d,r,k in product((1,3),(.01,.5),("harmonic","ridge")):
            cfg = dict(delay=d,reg=r,decoder=k,decoder_reg=.1 if k=="ridge" else None)
            yield cfg,_dmd(x,y,h,d,r,k),None
        return
    adaptive = arm=="AKR"
    features = _features(x,ids,adaptive)
    cache = {}
    for residual,width,reg in kernel._params(arm,True):
        if adaptive:
            specs = [(j,k,w) for j in range(4)
                     for k,w in (("linear",1.),("quadratic",1.),("rbf",.75))]
        elif arm=="KRR":
            specs = [(0,"rbf",width)]
        else:
            specs = [(0,"linear",1.)]
        if width not in cache:
            cache[width] = [kernel._Spectrum(features[j],k,w) for j,k,w in specs]
        model,mix = _kernel_model(cache[width],specs,x,y,h,ids,residual,reg,adaptive)
        yield dict(residual=bool(residual),width=width,reg=reg),model,mix


def _fit(arm,x,y,vx,vy,ids):
    trials, best = [], float("inf")
    for config,fn,mix in _candidates(arm,x,y,ids):
        error = fn(vx)-vy
        val = float(np.sqrt(np.mean(error**2,axis=(1,2))).mean())
        if not np.isfinite(val):
            raise ValueError("non-finite validation loss "+arm)
        trials.append(dict(config,val=val))
        if val<best:
            best, winner, choice, mixing = val,fn,trials[-1],mix
    return winner,dict(val=best,choice=choice,validation=[t["val"] for t in trials],
                       trials=trials,mixing=mixing)


def predict(x,y,vx,vy,q,mask):
    """Return standardized [N,2,100] predictions and JSON-compatible metadata."""
    ids = _sites(mask)
    x, vx = _pack(x,ids), _pack(vx,ids)
    if len(x)<3:
        raise ValueError("need at least three source trajectories")
    y, vy = _target(y,len(x)), _target(vy,len(vx))
    fit,meta,pred = {},{},{}
    try:
        from threadpoolctl import threadpool_limits
        scope = threadpool_limits(limits=1,user_api="blas")
    except ImportError:
        scope = nullcontext()
    with scope:
        for arm in ARMS:
            start = time.perf_counter()
            fit[arm],meta[arm] = _fit(arm,x,y,vx,vy,ids)
            meta[arm]["seconds"] = time.perf_counter()-start
        z = _pack(q,ids)
        for arm in ARMS:
            start = time.perf_counter()
            pred[arm] = fit[arm](z).astype("f4")
            if pred[arm].shape!=(len(z),2,100) or not np.isfinite(pred[arm]).all():
                raise ValueError("invalid prediction "+arm)
            meta[arm]["inference"] = time.perf_counter()-start
    return pred,meta
