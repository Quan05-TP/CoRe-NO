"""Evidence-weighted propagation with independent resolved and fast spectra."""
from functools import lru_cache

import numpy as np

from evolve import dispersion, panel


def _cov(a,b,law):
    sx,sy,tau,drift,noise = law
    dx,dy,dt=(a[:,None]-b).transpose(2,0,1)
    def matern(r):
        return (1+r)*np.exp(-r)
    # Two advected Matérn components share a direction. The high-frequency
    # part decorrelates faster. A time-independent spatial component carries
    # very slow modes. No family label is available to the operator.
    dx=dx-drift*dt
    r=np.sqrt((sx*dx)**2+(sy*dy)**2)
    return (.55*matern(r)*np.exp(-.5*(tau*dt)**2)
            +.30*matern(2.7*r)*np.exp(-.5*(2.8*tau*dt)**2)
            +.15*matern(.46*r))


def _laws():
    # The last two laws give opposite directions of drift.
    return [(.8,.8,.145,0.,.002),(.52,.52,.165,0.,.002),
            (1.,1.,.20,0.,.003),(.85,.85,.13,0.,.016),
            (1.35,.34,.18,0.,.01),(.34,1.35,.18,0.,.01),
            (1.45,.38,.24,.16,.012),(1.45,.38,.24,-.16,.012)]


@lru_cache(None)
def maps():
    xy=np.argwhere(panel.MASK)
    patch=np.indices((10,10)).reshape(2,-1).T+5
    obs=np.column_stack((np.tile(xy,(5,1)),np.repeat(np.arange(-4,1),15)))
    dst=np.column_stack((np.tile(patch,(2,1)),np.repeat([1,2],100)))
    result=[]
    for law in _laws():
        k=_cov(obs,obs,law)+law[-1]*np.eye(len(obs))
        c=_cov(obs,dst,law)
        inv=np.linalg.inv(k)
        u=inv.sum(0)
        prec=inv-np.outer(u,u)/u.sum()
        result.append((prec@c+u[:,None]/u.sum(),prec,
                       np.linalg.slogdet(k)[1]+np.log(u.sum())))
    return tuple(np.stack(a) for a in zip(*result))


def predict(q,axis=True,motion=True):
    mf,pf,df=dispersion._maps()
    ms,ps,ds=maps()
    ids=slice(None) if axis else slice(4)
    m=np.concatenate((mf[:4],ms[ids]))
    p=np.concatenate((pf[:4],ps[ids]))
    det=np.r_[df[:4],ds[ids]]
    z=q[:,:,panel.MASK].astype(float).reshape(len(q),-1)
    energy=np.einsum("lij,ij->il",z@p,z)/74
    log=-.5*(det[None]+74*np.log(np.maximum(energy,1.e-12)))
    w=np.exp(.35*(log-log.max(1,keepdims=True)))
    w/=w.sum(1,keepdims=True)
    pred=(z@m).reshape(len(m),len(q),2,100)
    if motion:
        # Forecast the common state and its difference separately. Retain
        # fast oscillations. Smooth weakly identified transport increments.
        slow=pred[4:]
        common=slow.mean(2,keepdims=True)
        pred[4:]=common+.45*(slow-common)
    return np.einsum("il,lijk->ijk",w,pred),w
