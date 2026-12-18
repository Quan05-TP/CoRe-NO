"""Conditional plane-wave evolution from the measured space-time trace.

Finite angular quadrature keeps the prior positive semidefinite. Each mode
propagates with frequency c|k| and exponential decay. A single trace infers
the mixing weights via restricted likelihood without target responses.
"""
from functools import lru_cache
import time
import numpy as np

from .panel import MASK

# Spatial spectral scale, propagation speed in cells per observation,
# retention, unresolved variance. Each hypothesis integrates 9 rings.
LAWS = ((.25,2.8,.87,.09),(.36,2.8,.94,.06),(.44,2.1,.88,.12),
        (.32,4.2,.87,.08),(.43,.42,.99,.07),(.66,.30,.98,.06),
        (.65,.35,.88,.15),(.39,.60,.90,.16))


def _cov(a,b,law):
    width,c,rho,_ = law
    dt = a[:,None,2]-b[:,2]
    xy = a[:,None,:2]-b[:,:2]
    # Divide the radial spectral measure of a 2D Gaussian into equiprobable bands.
    radii = width*np.sqrt(-2*np.log((np.arange(9)+.5)/9))
    angle = np.arange(24)*np.pi/24
    phase = xy@np.stack((np.cos(angle),np.sin(angle)))
    kernel = np.zeros_like(dt,dtype=float)
    for r in radii:
        kernel += np.cos(r*phase).mean(2)*np.cos(dt*r*c)
    return rho**np.abs(dt)*kernel/len(radii)


@lru_cache(None)
def _maps():
    xy = np.argwhere(MASK)
    patch = np.indices((10,10)).reshape(2,-1).T+5
    obs = np.column_stack((np.tile(xy,(5,1)),np.repeat(np.arange(-4,1),15)))
    q = np.column_stack((np.tile(patch,(2,1)),np.repeat([1,2],100)))
    matrices,precision,determinants = [],[],[]
    for law in LAWS:
        k = _cov(obs,obs,law)+law[-1]*np.eye(len(obs))
        c = _cov(obs,q,law)
        inv = np.linalg.inv(k)
        u = inv.sum(0)
        r = inv-np.outer(u,u)/u.sum()
        # Integrating out a constant mean makes the predictor affine-equivariant.
        matrices.append(r@c+u[:,None]/u.sum())
        precision.append(r)
        determinants.append(np.linalg.slogdet(k)[1]+np.log(u.sum()))
    return np.stack(matrices),np.stack(precision),np.array(determinants)


def predict(x,subset=None):
    maps,prec,det = _maps()
    z = x[:,:,MASK].reshape(len(x),-1).astype(float)
    if subset is not None:
        maps,prec,det=maps[subset],prec[subset],det[subset]
    energy = np.einsum("lij,ij->il",z@prec,z)/(z.shape[1]-1)
    loglik = -.5*(det[None]+(z.shape[1]-1)*np.log(np.maximum(energy,1.e-10)))
    w = np.exp(.35*(loglik-loglik.max(1,keepdims=True)))
    w /= w.sum(1,keepdims=True)
    result = np.einsum("il,lij->ij",w,z@maps)
    return result.reshape(len(x),2,100),w


def variants(q):
    start=time.perf_counter()
    pred,weights=predict(q)
    seconds=time.perf_counter()-start
    rows={"Modes":pred}
    info={"Modes":dict(seconds=seconds,weights=weights.mean(0).tolist())}
    for arm,idx,subset in (("ModeReverse",[3,2,1,0,4],None),
                           ("ModeSlow",list(range(5)),slice(4,None)),
                           ("ModeFast",list(range(5)),slice(0,4))):
        s=time.perf_counter()
        rows[arm],w=predict(q[:,idx],subset)
        info[arm]=dict(seconds=time.perf_counter()-s,weights=w.mean(0).tolist())
    return rows,info
