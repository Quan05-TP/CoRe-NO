"""Stationary response operators and exterior cross-prediction probes.

A bank entry predicts three signed changes from the same 75 numbers.
The probe predicts the most recent exterior change at a site that it
does not get to observe at any of the three times.
"""
from functools import lru_cache
import numpy as np
from threadpoolctl import threadpool_limits
from .geometry import CORE,points


def grid(layout):
    return np.asarray([(x,y,t)for t in (-2,-1,0)for x,y in points(layout)]
        +[(x,y,t)for t in (-1,0,1,2)for x,y in CORE],float)


def covariances(layout):
    coords=grid(layout)
    x,y,t=(coords[:,None]-coords[None]).transpose(2,0,1)
    r2=x*x+y*y
    r=np.sqrt(r2)
    fast=(t==0).astype(float)
    delta=np.eye(len(t))
    # Unknown speed and dispersion. Include diffuse arrivals, smooth
    # drifting patterns and a field refreshed at unrelated time steps.
    for width in (.6,1.4,3.2,7.,14.):
        a=np.exp(-.5*r2/width**2)
        b=(1.+r/width)*np.exp(-r/width)
        for v in (a,b):
            yield 0,v*fast
            for rate in (.10,.38,1.,2.):
                yield 1,v*np.exp(-.5*(rate*t)**2)
    for space in (.18,.37,.64,1.,1.5,2.1,3.,4.,5.8):
        for omega in (.32,.85,1.5,2.4,3.18):
            u=np.linspace(.06,.99,8)
            # Integrate over a common radial frequency and all 3D bearings.
            a=np.sinc((space/np.pi)*u[:,None,None]*r)*np.cos(omega*u[:,None,None]*t)
            yield 2,a.mean(0)
            yield 3,a[-3:].mean(0)
    for w in (1.2,3.,6.):
        for speed in (.3,1.1,2.4):
            for theta in np.arange(8)*(np.pi/4.):
                a=(x-speed*np.cos(theta)*t)**2+(y-speed*np.sin(theta)*t)**2
                yield 4,np.exp(-.5*a/w**2-.045*t*t)
    # The increments may have a short correlation time even when
    # snapshots have a strong shared static component.
    scene=.5*np.exp(-r2/10.)+.5*np.exp(-r2/90.)
    for w in (.75,1.5,2.6,4.2,7.,12.):
        for rate in (.15,.58,1.07,2.,5.):
            for k in (.08,.35,.8):
                a=(1.-k)*np.exp(-.5*(r/w)**2)+k*np.exp(-.5*(r/(w*.31))**2)
                b=(1.+np.abs(t)*rate)*np.exp(-rate*np.abs(t))
                yield 5,a*b+1.7*scene
                yield 6,a*b+28.*scene
    yield 7,delta


def contrasts():
    e=np.eye(139)
    v=e[75:].reshape(4,16,139)
    return np.diff(v,axis=0).reshape(48,139)


def solve(a):
    # Inverse covariance restricted to the subspace orthogonal to
    # the unknown common offset. Sum of every row is zero.
    w=np.linalg.inv(a)
    u=w.sum(2,keepdims=True)
    s=u.sum(1,keepdims=True)
    assert s.min()>0.
    p=w-u@u.transpose(0,2,1)/s
    h,d=np.linalg.slogdet(a)
    assert (h>0.).all()
    return p,d+np.log(s[:,0,0]/75.)


def probes(p):
    # Conditional residuals equal P_ii^{-1} (P x)_i for each
    # 3-coordinate block of the restricted precision matrix.
    idx=np.arange(75).reshape(3,25).T
    blocks=p[:,idx[:,:,None],idx[:,None,:]]
    w=np.linalg.inv(blocks)
    h=w[:,:,2]-w[:,:,1]
    out=(h[:,:,:,None]*p[:,idx]).sum(2)
    val=h[:,:,2]-h[:,:,1]
    assert val.min()>0
    eye=np.eye(75)[50:]-np.eye(75)[25:50]
    pred=eye-out
    np.testing.assert_allclose(pred[:,np.arange(25)[:,None],idx],0.,atol=1.e-8)
    return pred,val


def geometry(layout):
    p=np.asarray(points(layout))
    q=np.asarray(CORE)
    d=(p[:,None]-p[None]).reshape(-1,2)
    unique,u=np.unique(d,axis=0,return_inverse=True)
    a=np.eye(len(unique))[u.reshape(-1)]
    count=a.sum(0)
    v=(q[:,None]-p[None]).reshape(-1,2)
    dist=((unique[None]-v[:,None])**2).sum(2)
    exact=dist.min(1)==0
    # Make signed displacement matches first. Where none exist,
    # retain the distance and all equally close oriented witnesses.
    near=dist==dist.min(1,keepdims=True)
    weight=a@near.T
    weight=weight/weight.sum(0,keepdims=True)
    return weight,exact.reshape(16,25),dist.min(1).reshape(16,25),count


@lru_cache(maxsize=3)
def prepare(layout):
    with threadpool_limits(1):
        cls,prior=zip(*list(covariances(layout)))
        a=np.stack(prior)
        cls=np.asarray(cls)
        assert np.max(np.abs(a-a.transpose(0,2,1)))<1.e-11
        l=contrasts()
        # Observation variance is relative to the changing component.
        noise=np.where(np.isin(cls,[0,1,5,6]),.015,.006)
        obs=a[:,:75,:75]+noise[:,None,None]*np.eye(75)
        p,d=solve(obs)
        response=l@a
        cov=response[:,:,:75]
        flow=cov@p
        err=(response*l).sum(2)-(cov*flow).sum(2)
        assert err.min()>-1.e-7 and np.max(np.abs(flow.sum(2)))<1.e-7
        loo,variance=probes(p)
        labels=np.eye(8)[cls]
        w,ok,dist,_=geometry(layout)
        return tuple(np.ascontiguousarray(t,np.float32) for t in
                 (p,d,flow,err.clip(0.),loo,variance,labels,w,ok,dist))
