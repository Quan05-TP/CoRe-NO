"""Propagate a family of excitation bases through heterogeneous media.

Only the masked exterior channels enter data fitting. The proposal set
can be re-used across queries and includes no true medium or input field.
"""
from functools import lru_cache
from pathlib import Path
import sys,time
import numpy as np
from scipy.optimize import minimize
from . import pulse as P, groups as G
from . import mixture as M
from .resonance import plan


@lru_cache(None)
def coord(n):
    return (np.arange(n)+.5)*20/n


def source(n,marg,step,band):
    axis = np.arange(marg,20.001-marg,step)
    q = np.array(np.meshgrid(axis,axis,band,indexing="ij")).reshape(3,-1).T
    x = coord(n)
    h = np.exp(-.5*((x[None,None,:]-q[:,:2,None])/q[:,2:,None])**2)
    return q,(h[:,0,:,None]*h[:,1,None,:]).reshape(len(q),-1)


def green(n,c,m,cut,mode):
    grid = plan(mode)
    v,z = P.march(np.zeros_like(c),c,m,cut,grid,True)
    func = np.empty((len(grid),n,n))
    for i,h in enumerate(np.eye(len(grid))):
        func[i] = P.adjoint(c,m,cut,grid,z,h)[0]
    return func.reshape(len(grid),-1)


def lifting(v,mean_count=3.5):
    mu = v.mean(0)
    return mean_count*(v.T@v/len(v)+(mean_count-1)*np.outer(mu,mu))


@lru_cache(None)
def packet(mode,layer,n=40,m=6,step=.88,widths=(.72,1.1,1.48),number=10):
    epoch = 18 if layer else 13
    q,u = source(n,1.75 if layer else 3.33,step,widths)
    speed = np.linspace(.46,.84,number) if layer else np.linspace(.61,1.08,number)
    f = []
    for s in speed:
        g = green(n,np.full((n,n),s),m,epoch,mode)
        f.append(u@g.T)
    return q,speed,np.stack(f)


def evidence(x,v,eps):
    rows = []
    for k in range(len(v)):
        c = lifting(v[k])
        a,r,f,s = M.conditional(c,eps)
        size = ((x@a)**2).mean(axis=1).clip(1.e-10)
        rows.append((x@f,-.5*(r+75.*np.log(size)),size*np.trace(s)))
    pred,ll,within = [np.stack(u,axis=1)for u in zip(*rows)]
    return pred,ll,within


def order(x,mode,layer,r=2.4,eps=.04):
    q,speed,v = packet(mode,layer)
    f,l,u = evidence(x,v,eps)
    y,trust,w,b = M.average(f,l,u,r)
    return y,trust,l


def pursuit(x,v,steps=5,reg=.08,soft=.29,overlap=.16):
    # A bounded, nonnegative matched filter in the precision geometry.
    a = v.T@v/len(v)
    p = np.linalg.inv(np.linalg.cholesky(a+np.eye(len(a))*np.trace(a)*reg/len(a))).T
    q = x@p
    h = v@p
    size = (h*h).sum(1).clip(1.e-12)
    score = (q@h.T)
    norm = size**.5
    ids = []
    costs = []
    for j in range(steps):
        # Require a nonnegative amplitude on the next pulse. Interpolate
        # between free amplitude matching and the unit source prior.
        gain = (score.clip(0)/norm)**2
        unit = 2.*score-size
        rank = gain*soft+(1-soft)*unit
        if ids:
            cols = np.stack(ids,axis=1)
            rank[np.arange(len(rank))[:,None],cols] = -np.inf
        best = rank.argmax(1)
        ids.append(best)
        coef = (score[np.arange(len(x)),best]/size[best]).clip(.36,1.35)
        coef = (1.-overlap)*coef+overlap
        q = q-coef[:,None]*h[best]
        costs.append((q*q).mean(1))
        score = q@h.T
    return np.stack(ids,1),np.stack(costs,1)


def proposals(x,mode,layer,eps=.04,reg=.08,soft=.29):
    q,speed,v = packet(mode,layer)
    _,_,ll = order(x,mode,layer,eps=eps)
    p = np.zeros((len(x),len(speed),5,3))
    score = np.zeros((len(x),len(speed),5))
    for j,h in enumerate(v):
        ids,cost = pursuit(x,h[:,:75],reg=reg,soft=soft)
        p[:,j] = q[ids]
        score[:,j] = cost
    return p,speed,score,ll


@lru_cache(None)
def speed_basis(n,layer):
    # Smoothly perturbed log-speed. Vertical modes for layered media.
    # A second family has local variations in both coordinates.
    t = coord(n)
    if layer:
        a = np.arange(1,13)
        h = np.cos(a[:,None,None]*t[None,:,None]*np.pi/20.)
        fund = h[:6]*np.sin(t[None,None,:]*np.pi*.1)
        rows = np.concatenate([np.broadcast_to(h,(len(h),n,n)),fund*.44])
        return rows.reshape(len(rows),-1).T*.062
    a,b = np.indices((5,5)).reshape(2,-1)*4.+2.
    d = (t[None,:,None]-a[:,None,None])**2+(t[None,None,:]-b[:,None,None])**2
    return (np.exp(-.5*d/(2.8**2))*.113).reshape(len(d),-1).T


def latent(p,base,layer,count,n,moving=True):
    t = coord(n)
    i = count*3
    q = p[:i].reshape(count,3)
    h = (t[None,None,:]-q[:,:2,None])/q[:,2:,None]
    y = np.exp(-.5*(h*h))
    a,b = y[:,0],y[:,1]
    z = a.T@b
    def back_source(g):
        ux = ((b@g.T)*a)
        uy = ((a@g)*b)
        v = (ux*h[:,0]).sum(1)
        w = (uy*h[:,1]).sum(1)
        l = (ux*(h[:,0]**2)+uy*(h[:,1]**2)).sum(1)
        return np.column_stack([v,w,l]).ravel()/np.repeat(q[:,2],3)
    lift = speed_basis(n,layer)
    s0 = base+p[i]*.08
    delta = (lift@p[i+1:]).reshape(n,n) if moving else np.zeros((n,n))
    # A differentiable speed bound to keep the wave solver stable.
    c = s0+.62*np.tanh(delta/.62)
    lo,hi = (.33,1.03) if layer else (.39,1.65)
    valid = (c>lo)&(c<hi)
    c = c.clip(lo,hi)
    def back(g,v):
        x = back_source(g)
        u = v*valid
        w = u*(1.-np.tanh(delta/.62)**2)
        return np.r_[x,u.sum()*.08,lift.T@w.ravel() if moving else np.empty(0)]
    return z,c,back


def tune(x,q,base,layer,mode,n=40,steps=40,strength=.0015,moving=True):
    if x.shape!=(75,):
        raise ValueError("single reader")
    count = len(q)
    u = np.r_[q.ravel(),0.,np.zeros(speed_basis(n,layer).shape[1] if moving else 0)]
    margin = 1.1 if layer else 2.35
    box = [(margin,20.-margin),(margin,20.-margin),(.52,1.8)]*count+[(-2.2,2.2)]
    box += [(-2.8,2.8)]*(len(u)-1-count*3)
    grid = plan(mode)
    cut = 18 if layer else 13
    m = int(np.ceil(n/20*(1.03 if layer else 1.65)/.52))
    power = float(x@x)+1.e-10
    def obj(p,final=False):
        v,c,back = latent(p,base,layer,count,n,moving)
        value,trace = P.march(v,c,m,cut,grid,not final)
        diff = value[:75]-x
        e = diff@diff/power
        extra = p[3*count:]
        penalty = float(extra@extra)
        if final:
            return value,e,penalty
        g,v = P.adjoint(c,m,cut,grid[:75],trace,diff)
        grad = back(g,v)/power
        grad[3*count:] += strength*extra
        return .5*(e+strength*penalty),grad
    res = minimize(obj,u,method="L-BFGS-B",jac=True,bounds=box,options=dict(maxiter=steps,
                          maxfun=2*steps,ftol=1.e-10,gtol=1.e-6))
    value,e,penalty = obj(res.x,True)
    return value,e,penalty,res.x,res.nfev
