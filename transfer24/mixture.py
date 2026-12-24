"""Analytic covariance transfer along a continuous propagation parameter.

The features are responses to a basis of unknown initial disturbances.
There is no speed lookup, case-level fitting to observations from another
trajectory, or call to a forward solver with the true initial conditions.
"""
import numpy as np
from . import resonance as R


def pulse_prior(n=20, widths=(2.,3.5,5.5), weight=None):
    """A separable prior gives a sum of Kronecker operators."""
    x = np.linspace(0.,R.N-1,n)
    u = np.arange(R.N)
    g = np.exp(-.5*((x[None,:,None]-u)/np.array(widths)[:,None,None])**2)
    if weight is None:
        weight = np.ones(len(widths))/len(widths)
    return g,np.asarray(weight,dtype=float)


def compression(grid,n=26,k=3,shape=None):
    """Gaussian matching of k independent random translated disturbances.

    First two moments of the sum are exact for the discrete prior.
    Expose the mean as its own feature when using the second moment.
    """
    g,w = pulse_prior(n) if shape is None else shape
    if not np.isclose(w.sum(),1.) or len(g)!=len(w):
        raise ValueError("weights")
    def apply(v):
        a = np.concatenate([(row@v@row.T).reshape(len(grid),-1)*np.sqrt(p)/len(row)
                            for row,p in zip(g,w)],1)
        mu = a @ np.concatenate([np.full(len(row)**2,np.sqrt(p)/len(row)) for row,p in zip(g,w)])
        return k*(a@a.T) + (k*k-k)*np.outer(mu,mu), k*mu
    return apply


def conditional(m, jitter=.001):
    """Conditional Y|X on a single chart with a signal-relative nugget."""
    xx,xy,yy = m[:75,:75],m[:75,75:],m[75:,75:]
    scale = np.trace(xx)/75.
    s = xx+jitter*scale*np.eye(75)
    l = np.linalg.cholesky(s)
    a = np.linalg.inv(l).T
    f = a@(a.T@xy)
    schur = yy - xy.T@f
    return a,2*np.log(np.diag(l)).sum(),f,schur


def grid_models(grid,speeds,damping,jitter=.001,boundary=2,clock=27):
    prior = compression(grid)
    for c in speeds:
        v = R.kernels(c,damping,grid,boundary,clock)
        m,mean = prior(v)
        a,r,f,s = conditional(m,jitter)
        yield (c,mean,a,r,f,s)


def responsibility(logw):
    x = np.exp(logw-np.max(logw,axis=-1,keepdims=True))
    return x / x.sum(axis=-1,keepdims=True)


def evidence(x, grid, speeds, damping=25, jitter=.001, boundary=2, clock=27):
    scores = []
    proposals = []
    uncertainties = []
    second = np.linalg.norm(x,axis=-1,keepdims=True)
    for c,mean,a,r,f,s in grid_models(grid,speeds,damping,jitter,boundary,clock):
        z = x@a
        scale = (z*z).mean(axis=1).clip(1.e-12)
        nll = .5*(r+75*np.log(scale))
        q = x@f
        scores.append(np.column_stack([-nll,scale,np.min(np.diag(s))*np.ones(len(x))]))
        proposals.append(q)
        uncertainties.append(scale*np.trace(s))
    if not np.isfinite(second).all():
        raise ValueError("input")
    return np.asarray(scores).transpose(1,0,2),np.asarray(proposals).transpose(1,0,2),np.asarray(uncertainties).T


def average(q,rate,v,r=1.):
    """Posterior mean, conditional power, dispersion across speed hypotheses."""
    p = responsibility(rate/r)
    y = (p[:,:,None]*q).sum(axis=1)
    within = (p*v).sum(axis=1)
    between = (p*((q-y[:,None])**2).sum(axis=2)).sum(axis=1)
    power = (y*y).sum(axis=1)
    trust = power/(power+within+between).clip(1.e-18)
    return y,trust,within,between
