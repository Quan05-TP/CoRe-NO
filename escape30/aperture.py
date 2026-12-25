"""Latent Fourier dispersion through the actual binning operator.

See FM4PDE data generator for the positive-control spectrum. Include
sub-pixel modes before conditioning. No file name, velocity, realization
index, snapshot time or forecast is accepted as an input to the reader.
"""
import numpy as np
from transport28.families import geometry, contrast


def periodic(mode, speed=2., epoch=8., power=5., tau=3., resolution=128,
             limit=None, reverse=False, point=False):
    grid=geometry(mode)
    x,y,t=grid.T
    if reverse:
        t[75:]=1.-t[75:]
    nodes=np.arange(resolution)+.5
    k=np.fft.fftfreq(resolution)*resolution
    if limit is not None:
        k=k[np.abs(k)<=limit]
    w=(nodes[None,:]*20.//resolution==np.arange(20)[:,None]).astype(float)
    w/=w.sum(1,keepdims=True)
    if point:
        h=np.exp((2j*np.pi/20.)*(np.arange(20)[:,None]+.5)*k)
    else:
        h=w@np.exp((2j*np.pi/resolution)*nodes[:,None]*k)
    a,b=np.indices((len(k),)*2).reshape(2,-1)
    r=np.hypot(k[a],k[b])
    spec=((2.*np.pi*r)**2+tau*tau)**(-power/2.)
    spec[r==0]=0.
    spec/=spec.sum()
    cov=np.zeros((107,107),np.float64)
    for i in range(0,len(r),2048):
        s=slice(i,i+2048)
        v=h[x.astype(int)[:,None],a[s]]*h[y.astype(int)[:,None],b[s]]
        step=speed*np.pi/10.*r[s]
        A=v*np.sqrt(spec[s])
        if epoch is None:
            mats=(A*np.cos(t[:,None]*step),A*np.sin(t[:,None]*step))
        else:
            mats=(A*np.cos((t+epoch)[:,None]*step),)
        for u in mats:
            cov+=u.real@u.real.T+u.imag@u.imag.T
    alter=np.concatenate([np.eye(91),np.vstack((np.zeros((75,16)),-np.eye(16)))],axis=1)
    z=alter@cov@alter.T
    return .5*(z+z.T)


def solver(cov, noise=1.e-12):
    q,l=contrast(cov[:75,:75],noise)
    v=q@cov[:75,75:]
    resid=cov[75:,75:]-cov[75:,:75]@v
    return q,l,v,.5*(resid+resid.T)
