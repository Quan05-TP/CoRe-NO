"""Propagator inferred from the spectral content of one ring of sensors.

Each Gaussian spatial band has a corresponding wave frequency. A mixture
of two bands permits field and increment covariance to differ even when
conditioning on exactly the same measurements. For stretched domains the
same transformed metric governs both propagation and spatial covariance.
"""
from functools import lru_cache
import numpy as np
from . import spectrum
from evolve import dispersion, panel


def _cov(delta,law):
    sx,sy,omega,viscosity,noise = law
    x,y,t = delta
    r = np.sqrt((sx*x)**2+(sy*y)**2)
    # Finite spectral sum with a positive discrete measure, even in time.
    theta = np.arange(32)*np.pi/32
    angles = np.cos(theta)
    radii = np.sqrt(-2*np.log((np.arange(24)+.5)/24))
    total = np.zeros_like(r)
    for scale,mass in ((.5,.33),(1.,.50),(2.,.17)):
        k = radii*scale
        spatial = np.cos(r[:,None,None]*k[None,:,None]*angles).mean(2)
        temporal = np.cos(omega*t[:,None]*k)*np.exp(-viscosity*(t[:,None]*k)**2)
        total += mass*(spatial*temporal).mean(1)
    return total


@lru_cache(None)
def bank():
    xy=np.argwhere(panel.MASK)
    patch=np.indices((10,10)).reshape(2,-1).T+5
    obs=np.column_stack((np.tile(xy,(5,1)),np.repeat(np.arange(-4,1),15)))
    dst=np.column_stack((np.tile(patch,(2,1)),np.repeat([1,2],100)))
    delta=np.abs(obs[:,None]-np.vstack((obs,dst)))
    pairs,rev=np.unique(delta.reshape(-1,3),axis=0,return_inverse=True)
    laws=[(.8,.8,.17,.0005,.0001),(1.1,1.1,.22,.001,.0003),
          (.65,.65,.15,.001,.0002),(.95,.95,.22,.012,.002),
          (1.45,.48,.27,.02,.005),(.48,1.45,.27,.02,.005),
          (1.6,.46,.25,.085,.012),(.46,1.6,.25,.085,.012)]
    out=[]
    for law in laws:
        full=_cov(pairs.T,law)[rev].reshape(delta.shape[:2])
        k=full[:,:75]+law[-1]*np.eye(75)
        u=np.linalg.solve(k,np.ones(75))
        p=np.linalg.inv(k)-np.outer(u,u)/u.sum()
        out.append((p@full[:,75:]+u[:,None]/u.sum(),p,
                    np.linalg.slogdet(k)[1]+np.log(u.sum())))
    return tuple(np.stack(a) for a in zip(*out))


def predict(q,axis=True,raw=False):
    sets=(dispersion._maps(),bank(),spectrum.maps())
    m,p,det=[np.concatenate([a[:4],b if axis else b[:4],c[4:] if axis else c[:4]])
             for a,b,c in zip(*sets)]
    z=q[:,:,panel.MASK].astype(float).reshape(len(q),-1)
    e=np.einsum("lij,ij->il",z@p,z)/74
    log=-.5*(det[None]+74*np.log(e.clip(1.e-12)))
    w=np.exp(.35*(log-log.max(1,keepdims=True)))
    w/=w.sum(1,keepdims=True)
    pred=(z@m).reshape(len(m),len(q),2,100)
    if not raw:
        slow=pred[4:]
        level=slow.mean(2,keepdims=True)
        pred[4:]=level+.5*(slow-level)
    return np.einsum("il,lijk->ijk",w,pred),w
