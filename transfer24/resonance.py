"""Response of a separable wave prior to unresolved initial excitations.

The coordinate units are arbitrary. c*dt and k*dt are assumed ranges,
never supplied by a query. The boundary convention is one of the
hypotheses diagnosed on the earlier wave release.
"""
import math
from functools import lru_cache
import numpy as np

from observatory.h22 import bank as B

N = 64
H = .005 / 29


@lru_cache(None)
def spectrum(n=N, boundary=2):
    if n < 8 or boundary not in (0,1,2):
        raise ValueError("grid")
    x = np.arange(n)
    if boundary == 0:
        # Symmetric extension about the outer pixel faces.
        a = np.pi*x/n
        p = np.cos((x[:,None]+.5)*a[None])*np.sqrt(2./n)
        p[:,0] /= math.sqrt(2.)
        w = 4.*np.sin(a/2.)**2
        w += w*w/12.
    else:
        # The outer rows have zero acceleration along the outward
        # coordinate. Tangential acceleration need not vanish.
        b = boundary
        stencil = ([-1.,2.,-1.] if b==1 else np.array([1.,-16.,30.,-16.,1.])/12.)
        m = np.zeros((n,n))
        for i in range(b,n-b):
            m[i,i-b:i+b+1] = stencil
        j = np.r_[0:b,n-b:n]
        p = np.eye(n)
        w = np.zeros(n)
        h = m[b:-b,b:-b]
        w[b:-b],p[b:-b,b:-b] = np.linalg.eigh(h)
        p[b:-b,j] = np.linalg.solve(h, -m[b:-b,j])
        if np.max(np.abs(m@p-p*w[None])) > 1.e-10:
            raise ValueError("eigenbasis")
    return w[:,None]+w[None],p,np.linalg.inv(p)


def oscillator(c,k,t,boundary=2):
    """Displacement response for zero initial velocity on all modes."""
    r,_,_ = spectrum(boundary=boundary)
    a = (np.asarray(c)[...,None,None]*H*N)**2*r
    b = .5*np.asarray(k)[...,None,None]*H
    f = a-b*b
    t = np.asarray(t)[...,None,None]
    # Zero and overdamped modes use the continuous limit of sin(wt)/w.
    w = np.sqrt(np.maximum(f,1.e-28))
    z = w*t
    p = np.cos(z)+(b/w)*np.sin(z)
    if np.any(f<0):
        wave = np.sqrt(np.maximum(-f,1.e-28))
        p = np.where(f<0, np.cosh(wave*t)+(b/wave)*np.sinh(wave*t), p)
    return np.exp(-b*t)*p


def propagate(u,c,k,frame,boundary=2):
    _,p,q = spectrum(boundary=boundary)
    return p@(oscillator(c,k,frame,boundary)*(q@u@q.T))@p.T


@lru_cache(None)
def pixel(n=N):
    edges = np.rint(np.linspace(0,n,21)).astype(int)
    return np.add.reduceat(np.eye(n),edges[:-1],axis=0)/np.diff(edges)[:,None]


def plan(mode):
    g = B.geometry(mode)[0]
    i,j = np.indices((4,4)).reshape(2,-1)+8
    return np.concatenate([g,np.column_stack([i,j,np.full(16,2)])])


def kernels(c,k,grid,boundary=2,start=27):
    """Pull back each selected spatial cell to an initial-field functional.

    Each requested row is either a direct observation or an increment.
    """
    _,p,q = spectrum(boundary=boundary)
    mat = pixel()@p
    i,j,dt = np.asarray(grid).T
    uniq,idx = np.unique(dt, return_inverse=True)
    coeff = oscillator(c,k,start+uniq,boundary)
    for a,t in enumerate(uniq):
        if t>0:
            coeff[a] -= oscillator(c,k,start+t-1,boundary)
    return q.T@(coeff[idx]*mat[i,:,None]*mat[j,None,:])@q


def stimuli(seed,n,n_bumps=(2,3),limits=(.025,.10)):
    rng = np.random.default_rng(seed)
    count = rng.choice(n_bumps,n)
    q = rng.uniform(size=(n,max(n_bumps),3))
    q[:,:,:2] *= N-1
    q[:,:,2] = (N-1)*(limits[0]+q[:,:,2]*(limits[1]-limits[0]))
    return q,np.arange(max(n_bumps))[None,:] < count[:,None]


def gaussian(params):
    """Rows of separable unit-height initial fields."""
    x = np.arange(N)
    z = (x-params[...,:2,None])/params[...,2:,None]
    return np.exp(-.5*z*z)


def initial(params, active):
    h = gaussian(params)
    return (h[...,0,:]*active[...,None]).swapaxes(-1,-2)@h[...,1,:]
