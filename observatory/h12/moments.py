"""Conditional signed change and uncertainty under 72 common physics laws.

Sixteen orthonormal center coordinates plus a complementary outer block.
Neither task labels nor an interior measurement enters these maps.
"""
import numpy as np
from functools import lru_cache
from observatory import inputs,calibrate
from observatory.h11 import policy as old
from candidate import physics

CENTER=calibrate.CENTER
NAMES=("SpectralProbe","Trace","Cone","ConeLocal","Conditional","Tempered","Aligned")
N=len(NAMES)
FREQ=np.arange(4)
U=np.cos(np.pi/4*(FREQ[:,None]+.5)*FREQ)/np.sqrt(2)
U[:,0]/=np.sqrt(2)
BASIS=np.kron(U,U)
BAND=(FREQ[:,None]**2+FREQ**2).ravel()

@lru_cache(maxsize=1)
def bank():
    table,noise=old._table()
    site=np.column_stack((old.CENTER,np.ones(16,dtype=int)))
    now=old._cov(table,site,site)
    later=old._cov(table,site+[0,0,1],site)
    cov=2*now-later-later.transpose(0,2,1)
    return table,noise,cov

@lru_cache(maxsize=10)
def constants(layout):
    table,noise,cov=bank()
    sites=np.asarray(layout).reshape(15,2)
    obs=old._history(sites)
    k=old._cov(table,obs,obs)+noise[:,None,None]*np.eye(75)
    _,_,_,r,det=old._condition(k)
    c=old._response(table,obs)
    link=r@c
    posterior=cov-c.transpose(0,2,1)@link
    def diag(x):
        return np.diagonal(BASIS.T@x@BASIS,axis1=1,axis2=2).clip(1e-12)
    return (r,det,link@BASIS),diag(posterior),diag(cov)

def compute(z,xy,candidates):
    params,post,total=constants(tuple(xy.ravel()))
    _,w,scale,d=old._evidence(z,params)
    prob=w[...,None]
    mu=(prob*d).sum(1)
    conflict=(prob*(d-mu[:,None])**2).sum(1)
    noise=(w*scale)@post
    prior=(w*scale)@total
    energy=noise+conflict
    # Bayes direction under the bank. Two conservative variants remove
    # uncertain signs and suppress excursions with poor variance reduction.
    snr=mu**2/(energy+1e-12)
    confidence=np.clip(1-energy/(prior+1e-12),0,1)
    agreement=np.abs((prob*np.sign(d)).sum(1))
    tempered=mu*np.sqrt(confidence)
    aligned=mu*agreement
    actions=[(candidates[k][:,1,CENTER]-candidates[k][:,0,CENTER])@BASIS for k in NAMES[:4]]
    actions=np.stack(actions+[mu,tempered,aligned],axis=2)
    # Continuous decision per coefficient. Independent analytic benchmark
    # always allowed to use the identical posterior and same priors.
    rms=np.sqrt(prior+1e-8)
    aux=np.stack([confidence,agreement,np.log1p(snr),conflict/(energy+1e-10),
                  np.log1p(energy),np.broadcast_to(BAND/18.,mu.shape),
                  np.broadcast_to(np.sum(w*w,1)[:,None],mu.shape),
                  np.broadcast_to(np.diff(z.astype(float),axis=1).std((1,2))[:,None],mu.shape),
                  rms],axis=2)
    features=np.concatenate((actions,aux),axis=2).astype("f4")
    if not np.isfinite(features).all():
        raise ValueError("nonfinite candidates")
    return features

def decode(prior,x):
    out=prior.copy().astype("f8")
    mid=out.mean(1)[:,CENTER]
    half=.5*(x@BASIS.T)
    out[:,0,CENTER]=mid-half
    out[:,1,CENTER]=mid+half
    return out
