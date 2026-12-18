"""Deterministic temporal controls using the same observed entries as the networks.

Eight source-validation trials per method. AKR adapts the earlier separable
kernel approach to a regular output grid. Every training response site has
support, so there is no extrapolation gate over missing reference sites.
Use twelve object kernels and five cosine-domain spatial filters. Fit their
convex coefficients on leave-one-response-out predictions at fixed designs.
All source data transformations, including bandwidth selection, are frozen
before a query is evaluated. No identifier or target-domain statistic is used.
"""
from __future__ import annotations

import time

import numpy as np

from . import panel


ARMS = ("Ridge","KRR","AKR")


def _pack(layout,x):
    x = np.asarray(x)
    t = 3 if layout=="three" else 1
    if x.ndim!=4 or x.shape[1:]!=(t,20,20) or len(x)<1:
        raise ValueError("wrong layout or number of observations")
    # Exclude all unobserved entries before any arithmetic.
    z = x.reshape(len(x),t,400)[:,:,panel.indices(layout)].astype(float)
    if not np.isfinite(z).all():
        raise ValueError("non-finite observations")
    return z


def _target(y,n):
    v = np.asarray(y,dtype=float)
    if v.shape!=(n,100) or not np.isfinite(v).all():
        raise ValueError("expected finite response matrix [N, 100]")
    return v


def _distance(x,z):
    return np.maximum((x*x).sum(1)[:,None]+(z*z).sum(1)-2.*(x@z.T),0.)


def _bank(layout,z):
    # The first descriptor includes all measurement values without pooling.
    p = panel.GRID[panel.indices(layout)].astype(float)
    w = np.exp(-_distance(p,p)/12.)
    w /= w.sum(1,keepdims=True)
    now = z[:,-1]
    detail = now-now@w.T
    if z.shape[1]==3:
        slope = z[:,2]-z[:,0]
        acceleration = z[:,2]-2*z[:,1]+z[:,0]
        temporal = np.hstack((now,2*slope,acceleration))
        trend = np.hstack((detail,slope,acceleration))
    else:
        temporal = np.hstack((now,2*detail))
        trend = detail
    return z.reshape(len(z),-1),now if z.shape[1]==3 else now@w.T,temporal,trend


def _gram(train, kind, width):
    if kind=="rbf":
        d = _distance(train,train)
        vals = d[np.triu_indices(len(d),k=1)]
        scale = max(float(np.median(vals)),1.e-12)
        def fn(q):
            return np.exp(-_distance(q,train)*(width/scale))
    else:
        mean = train.mean(0,keepdims=True)
        c = train-mean
        scale = max(float(np.mean((c*c).sum(1))),1.e-12)
        def fn(q):
            g = ((q-mean)@c.T)/scale
            return g if kind=="linear" else g+.25*g*g
    return fn


class _Spectrum:
    """Centered Gram with a free output intercept, using PRESS at fixed design."""
    def __init__(self,train,kind,width=1.):
        self.gram = _gram(train,kind,width)
        k = self.gram(train)
        self.mean = k.mean(0,keepdims=True)
        k = k-self.mean-self.mean.T+self.mean.mean()
        eig,self.u = np.linalg.eigh((k+k.T)*.5)
        self.eig = np.maximum(eig,0.)

    def query(self,x):
        k = self.gram(x)-self.mean
        return (k-k.mean(1,keepdims=True))@self.u

    def project(self,y):
        m = y.mean(0,keepdims=True)
        return m,self.u.T@(y-m)

    def predict(self,q,proj,reg):
        m,b = proj
        return m+q@(b/(self.eig+reg)[:,None])

    def loo(self,proj,reg,y):
        m,b = proj
        shrink = self.eig/(self.eig+reg)
        fitted = m+self.u@(shrink[:,None]*b)
        diag = 1./len(y)+(self.u*self.u)@shrink
        return y-(y-fitted)/np.maximum(1.-diag[:,None],1.e-12)


def _spatial():
    k = np.arange(10,dtype=float)
    u = np.cos(np.pi*(k[:,None]+.5)*k/10)*np.sqrt(.2)
    u[:,0] /= np.sqrt(2.)
    u = np.kron(u,u)
    d = 2.-2.*np.cos(np.pi*k/10)
    eig = (d[:,None]+d[None,:]).ravel()
    # Include the identity, moderate and broad diffusion and a smoother
    # thin-plate penalty. Every filter preserves the constant mode.
    return u,np.stack((np.ones(100),1/(1+.1*eig),1/(1+eig),
                       1/(1+6*eig),1/(1+eig*eig)))


def _mix(loo,y,filters):
    residual = loo[:,None,:,:]*filters[None,:,None,:]-y
    e = residual.reshape(len(loo)*len(filters),-1)
    c = (e@e.T)/e.shape[1]
    r = c.diagonal()
    w = np.zeros(len(c))
    w[r.argmin()] = 1.
    for _ in range(96):
        cross = c@w
        current = w@cross
        gap = current-cross
        step = np.clip(gap/np.maximum(current+r-2.*cross,1.e-18),0.,1.)
        drop = gap*step
        j = drop.argmax()
        if drop[j]<=1.e-15*max(current,1.e-15):
            break
        w *= 1.-step[j]
        w[j] += step[j]
    return w.reshape(len(loo),len(filters))


def _params(arm,skip):
    if arm=="KRR":
        path = [(.125,.003),(.5,.03),(1.,.1),(2.,.01)]
        if not skip:
            path += [(.0625,.01),(.25,.3),(1.,.001),(4.,.1)]
    else:
        levels = (.001,.03,.3,3.) if skip else (.0001,.001,.01,.03,.1,.3,1.,10.)
        path = [(None,r) for r in levels]
    return [(res,w,r) for res in range(1+int(skip)) for w,r in path]


def _fit(arm,layout,x,y,vx,vy,skip):
    harmonic = panel.harmonic(layout) if skip else None
    base = x[:,-1]@harmonic if skip else 0.
    vbase = vx[:,-1]@harmonic if skip else 0.
    adaptive = arm=="AKR"
    if adaptive:
        basis,filters = _spatial()
        features,vfeatures = _bank(layout,x),_bank(layout,vx)
        specs = [(j,k,w) for j in range(4)
                 for k,w in (("linear",1.),("quadratic",1.),("rbf",.75))]
    else:
        features,vfeatures = (x.reshape(len(x),-1),),(vx.reshape(len(vx),-1),)
        specs = [(0,"linear",1.)]
    trial = []
    spectra = {}
    winner = None
    for residual,width,reg in _params(arm,skip):
        if arm=="KRR":
            specs = [(0,"rbf",width)]
        if width not in spectra:
            models = [_Spectrum(features[i],k,w) for i,k,w in specs]
            vt = [m.query(vfeatures[i]) for m,(i,_,_) in zip(models,specs)]
            spectra[width] = (models,vt)
        models,vt = spectra[width]
        target = y-base if residual else y
        if adaptive:
            target = target@basis
        proj = [m.project(target) for m in models]
        if adaptive:
            obj = np.stack([m.loo(z,reg,target) for m,z in zip(models,proj)])
            weights = _mix(obj,target,filters)
            coeff = weights@filters
        else:
            coeff = np.ones((1,100))
        estimate = sum(m.predict(v,z,reg)*c for m,v,z,c in zip(models,vt,proj,coeff))
        if adaptive:
            estimate = estimate@basis.T
        if residual:
            estimate += vbase
        loss = float(np.sqrt(((estimate-vy)**2).mean(1)).mean())
        if not np.isfinite(loss):
            raise ValueError("non-finite validation risk")
        trial.append(dict(residual=bool(residual),width=width,reg=reg,val=loss))
        if winner is None or loss<best:
            best = loss
            winner = (models,specs,proj,reg,residual,coeff)
            mixing = weights.tolist() if adaptive else None
    def infer(q):
        models,specs,proj,reg,residual,coeff = winner
        features = _bank(layout,q) if adaptive else (q.reshape(len(q),-1),)
        pred = sum(m.predict(m.query(features[i]),z,reg)*c
                   for m,(i,_,_),z,c in zip(models,specs,proj,coeff))
        if adaptive:
            pred = pred@basis.T
        if residual:
            pred += q[:,-1]@harmonic
        return pred
    vals = [r["val"] for r in trial]
    return infer,dict(val=min(vals),choice=trial[vals.index(min(vals))],validation=vals,
                      trials=trial,mixing=mixing)


def predict(layout,x,y,vx,vy,q,skip=True):
    """Return physical-model outputs in standardized coordinates and fit metadata."""
    fit,meta,pred = {},{},{}
    for arm in ARMS:
        t = time.perf_counter()
        features,valid = _pack(layout,x),_pack(layout,vx)
        if len(features)<3:
            raise ValueError("need at least three training examples")
        fit[arm],meta[arm] = _fit(arm,layout,features,_target(y,len(features)),
                                  valid,_target(vy,len(valid)),bool(skip))
        meta[arm]["seconds"] = time.perf_counter()-t
    for arm in ARMS:
        t = time.perf_counter()
        pred[arm] = fit[arm](_pack(layout,q)).astype("f4")
        if pred[arm].shape!=(len(q),100) or not np.isfinite(pred[arm]).all():
            raise ValueError("invalid "+arm+" prediction")
        meta[arm]["inference"] = time.perf_counter()-t
    return pred,meta
