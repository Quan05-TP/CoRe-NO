"""Finite bandwidth conditional response, without estimated physical units.

Fit a family of power spectra jointly over space and time. Each wave
has a shared radial variable in its spatial wavenumber and angular
frequency. Competing non-wave hypotheses have identical access.
"""
import numpy as np
from . import coherence as C


def dictionary(xyz,which="band"):
    diff=np.abs(xyz[:,None]-xyz[None]).reshape(-1,3).astype(float)
    r,t=np.unique(diff,axis=0,return_inverse=True)
    dx,dy,dt=r.T
    z,w=np.polynomial.legendre.leggauss(64)
    u=(1.+z)*.5
    weights=w*.5
    if which=="blue":weights=weights*(1.+8.*u*u)
    if which=="red":weights=weights/(1.+8.*u*u)
    weights/=weights.sum()
    freqs=np.array([.33,.55,.81,1.12,1.51,2.01,2.64,3.31])
    speeds=np.array([.16,.26,.414,.66,1.04,1.64,2.55,3.67])
    time=np.cos(freqs[:,None,None]*(dt[:,None]*u))
    waves=[]
    tags=[]
    for a in (.76,1.,1./.76):
        length=np.hypot(dx*a,dy/a)
        for k in speeds:
            spatial=np.sinc((k/np.pi)*length[:,None]*u)
            waves.append(np.einsum("bk,abk->ab",spatial*weights,time))
            tags.extend((1,k,w,a)for w in freqs)
    comp,info=C.frame(diff,[],[.62,1.23,2.46,4.92,9.84,19.68],
                      [.009,.05,.21,.6,1.35],[],[])
    val=np.concatenate([np.vstack(waves)[:,t.reshape(-1)],comp])
    return val.reshape(-1,len(xyz),len(xyz)),np.vstack([tags,info])


def logprior(m,classes=(0,1,2)):
    prior=sum((m[:,0]==k)/(m[:,0]==k).sum()for k in classes)
    return np.where(prior>0.,np.log(prior.clip(1.e-100)),-np.inf)


def dev(x,xyz,which="band"):
    return C.exterior(x,xyz,which,dictionary)
