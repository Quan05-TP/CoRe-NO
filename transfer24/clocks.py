"""Sparse inversion with multiple clocks and continuous pulse locations.

Every candidate predicts the measured signal as well as the withheld field.
An exterior-only pursuit across locally maximal clock hypotheses and
a fitted residual decide which continuous fits get refined.
"""
from pathlib import Path
import sys, time
import numpy as np
from . import excitation as E, mixture as M, resonance as R
B = R.B


def peaks(scores,n=6,avoid=3):
    if scores.shape[1]<(2*avoid+1)*n:
        raise ValueError("grid is too small")
    v = scores.copy()
    ids = []
    for i in range(n):
        j = v.argmax(1)
        ids.append(j)
        v[np.abs(np.arange(v.shape[1])[None,:]-j[:,None])<=avoid] = -np.inf
    return np.column_stack(ids)


def propose(x,v,h,ridge=.003,n=3):
    # Iterate pursuit in the metric induced by the response covariance.
    a = v.T@v/len(v)
    l = np.linalg.cholesky(a+np.eye(len(a))*ridge*np.trace(a)/len(a))
    p = np.linalg.inv(l).T
    f,g = x@p,v@p
    cf = (f*f).sum(1).clip(1.e-12)
    size = (g*g).sum(1)
    q = f.copy()
    s = []
    cost = []
    rows = np.arange(len(x))
    for i in range(n):
        dot = q@g.T
        value = dot*2.-size
        # Favor matching a shape when a pulse falls between grid points.
        value = .82*value+.18*dot.clip(0)**2/size.clip(1.e-10)
        choice = value.argmax(1)
        s.append(h[choice])
        q -= g[choice]*(.5+.5*(dot[rows,choice]/size[choice].clip(1.e-10)).clip(.5,1.5))[:,None]
        if i:
            cost.append((q*q).sum(1)/cf)
    return np.stack(s,1),np.stack(cost,1)


def spans(x,mode,speeds=None,damping=25.,jitter=.0001,n=21,
          widths=(2.,3.4,4.8,6.),budget=6,avoid=3):
    if speeds is None:
        speeds = np.arange(97.,562.,3.)
    if x.shape!=(len(x),75):
        raise ValueError("layout")
    grid = R.plan(mode)
    scores,p,v = M.evidence(x,grid,speeds,damping,jitter,2,27)
    y,q,u,w = M.average(p,scores[:,:,0],v)
    ids = peaks(scores[:,:,0],budget,avoid)
    seeds = np.zeros((len(x),budget,3,3))
    cost = np.zeros((len(x),budget,2))
    widths = tuple(widths)
    prior = E.dictionary(n,widths)
    for j in np.unique(ids):
        r,k = np.where(ids==j)
        shape = E.sample(R.kernels(speeds[j],damping,grid[:75],2,27),n,widths)
        seeds[r,k],cost[r,k] = propose(x[r],shape,prior)
    ll = np.take_along_axis(scores[:,:,0],ids,axis=1)
    order = (cost.min(2)+(ll[:,0:1]-ll).clip(0.,150.)*.005).argsort(1,kind="stable")
    return dict(linear=y,trust=q,within=u,between=w,likelihood=ll,
                speed=speeds[ids],cost=cost,seed=seeds,order=order)


def refine(x,mode,proposals,rank,steps=16,chunk=6,damping=25.):
    a = np.arange(len(x)),rank
    initial = proposals["seed"][a]
    speed = proposals["speed"][a]
    ans = []
    for k in (2,3):
        rows = []
        for i in range(0,len(x),chunk):
            t = slice(i,i+chunk)
            rows.append(E.joint(x[t],initial[t,:k],speed[t],mode,
                                steps=steps,damping=damping,fit_drag=True))
        y,params,error,accept = map(np.concatenate,zip(*rows))
        pars = np.zeros((len(y),11))
        pars[:,:3*k] = params[:,:3*k]
        pars[:,-2:] = params[:,-2:]
        e = error/(x*x).sum(1).clip(1.e-13)
        ans.append(np.column_stack([e,accept,np.full(len(y),k),pars,y[:,75:]]))
    return np.stack(ans,axis=1)


def search(x,mode,prop,rounds=4,steps=16,stop=1.e-9,universal=False):
    x = x.astype(float)
    n = len(x)
    best = np.full(n,np.inf)
    fits = np.zeros((n,2*rounds,30))
    valid = np.zeros((n,2*rounds),bool)
    for i in range(rounds):
        idx = best>stop
        # For a mixed archive, spend the last attempts on plausible but
        # unresolved cases. Use no decisions based on frequency in a batch.
        if universal and i>=2:
            idx &= best<.45
        if not np.any(idx):
            break
        subset = {k:prop[k][idx] for k in ("speed","seed","order")}
        out = refine(x[idx],mode,subset,subset["order"][:,i],steps=steps)
        fits[idx,2*i:2*i+2] = out
        valid[idx,2*i:2*i+2] = True
        best[idx] = np.minimum(best[idx],out[:,:,0].min(1))
        print("refine",mode,i,idx.sum(),(best<1.e-6).sum(),(best<.003).sum(),flush=True)
    return dict(fits=fits,valid=valid)


def summarize(record,limit=None):
    fits = record["fits"][:,:limit]
    valid = record["valid"][:,:limit]
    ids = np.where(valid,fits[:,:,0],np.inf).argmin(1)
    selected = fits[np.arange(len(fits)),ids]
    return selected[:,-16:],selected[:,0],selected[:,12:14]


def replay(work,root,mode):
    from . import legacy as L
    tic = time.perf_counter()
    p = np.load(root/("historical_"+mode+".npz"),allow_pickle=False)
    x,d = L.history(work)
    x = x[:,B.geometry(mode)[1]].astype(float)
    y = d[:,-1,3:7,3:7].reshape(len(x),16).astype(float)
    subset = np.flatnonzero(p["mismatch"]>1.e-8)
    z = x[subset]
    print("subset",mode,len(z),flush=True)
    prop = spans(z,mode)
    print("profile seconds",time.perf_counter()-tic,flush=True)
    rec = search(z,mode,prop,rounds=6,steps=17)
    np.savez(root/f"clocks_{mode}.npz",index=subset,**prop,**rec)
    for j in range(1,7):
        f,e,_ = summarize(rec,2*j)
        a = p["vector"].copy()
        apply = e<p["mismatch"][subset]
        a[subset[apply]] = f[apply]
        print(j,apply.sum(),(e<1.e-8).sum(),B.status(y,a)["gain"],
              round(time.perf_counter()-tic,2),flush=True)


if __name__=="__main__":
    replay(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
