"""Continuous source and medium coordinates with analytic cotangents.

All distances are measured on the 20 by 20 reference grid. The medium
is unknown. Controls include a frequency prior, an interface prior and
a mixture of local changes in transit time. Only development routines
can consume a dense trajectory.
"""
from functools import lru_cache
import numpy as np
from scipy.special import expit
from transfer24 import inverse as I
P=I.P


def emit(q,n,normalized=False):
    t=I.coord(n)
    r=(t[None,None,:]-q[:,:2,None])/q[:,2:,None]
    a,b=np.exp(-.5*r*r).transpose(1,0,2)
    u=a.T@b
    amp=1.
    if normalized:
        peak=np.unravel_index(u.argmax(),u.shape)
        amp=u[peak]
        u=u/amp
    def back(g):
        if normalized:
            k=(u*g).sum()
            g=g/amp
            g[peak]-=k/amp
        z=(b@g.T)*a
        v=(a@g)*b
        return np.column_stack([(z*r[:,0]).sum(1),(v*r[:,1]).sum(1),
            (z*(r[:,0]**2)+v*(r[:,1]**2)).sum(1)])/q[:,2:]
    return u,back


@lru_cache(None)
def lateral(n):
    p=I.coord(n)
    j=np.arange(1,11)
    f=np.sin(np.pi*p[:,None]*j*.1)/j
    # Limit lateral wiggles through a normalized random basis.
    f=f/np.sqrt((f*f).mean(0).sum())
    return np.column_stack([np.ones(n)*.11,f*.08])


def layers(n,offset,base,count=4,blur=.33):
    """Soft indicator fronts with correlated lateral deviations."""
    p=I.coord(n)
    w=lateral(n)
    l=w.shape[1]
    h=offset[:count]
    u=offset[count:].reshape(count-1,l)
    center=(np.arange(1,count)[:,None]+.13*w[:,1:].sum(1))/count*20.
    arg=(p[None,:,None]-center[:,None,:]-(u@w.T)[:,None,:]*(20./count))/blur
    z=expit(arg)
    c=base+.12*h[0]+.12*np.einsum("i,ijk->jk",np.diff(h),z)
    def back(g):
        t=(z*g).sum((1,2))
        dh=np.diff(np.r_[g.sum(),t,0.])*(-.12)
        f=(g[None]*z*(1.-z)).sum(1)
        du=((-.12*20./(count*blur))*np.diff(h)[:,None]*f)@w
        return np.r_[dh,du.ravel()]
    return c,back


@lru_cache(None)
def centers():
    return np.array([[5.,5.],[5.,15.],[15.,5.],[15.,15.]])


def lenses(n,offset,base):
    t=I.coord(n)
    h=offset[1:].reshape(4,4)
    k=centers()+h[:,:2]*3.3
    s=2.5+h[:,2]*.475
    weight=.42+h[:,3]*.128
    r=(t[None,None,:]-k[:,:,None])/s[:,None,None]
    z=np.exp(-.5*(r[:,0,:,None]**2+r[:,1,None,:]**2))
    # Parameterize by mean speed rather than the unobserved pedestal.
    speed=base+.088*offset[0]
    c=np.einsum("i,ijk->jk",weight,z)
    c=c-c.mean()+speed
    def back(g):
        g0=(g-g.mean())[None]*z
        a,b=g0.sum(2),g0.sum(1)
        return np.r_[.088*g.sum(),np.column_stack([
            (a*r[:,0]).sum(1)*weight*3.3/s,(b*r[:,1]).sum(1)*weight*3.3/s,
            (a*r[:,0]**2+b*r[:,1]**2).sum(1)*weight*.475/s,g0.sum((1,2))*.128]).ravel()]
    return c,back


def wavelet(n,offset,base,layer):
    mat=I.speed_basis(n,layer)
    h=np.tanh((mat@offset[1:])/.62)
    c=base+.08*offset[0]+.62*h
    def back(g):
        return np.r_[.08*g.sum(),mat.T@(g.ravel()*(1.-h*h))]
    return c.reshape(n,n),back


def dimension(kind,layer,n=40):
    if kind=="old":
        return 1+I.speed_basis(n,layer).shape[1]
    if kind.startswith("layer"):
        count=int(kind[5:])
        return count+(count-1)*lateral(n).shape[1]
    if kind=="lens":
        return 17
    raise ValueError(kind)


def field(n,offset,base,layer,kind,blur=.33):
    if kind=="old":
        c,v=wavelet(n,offset,base,layer)
    elif kind=="lens":
        c,v=lenses(n,offset,base)
    else:
        c,v=layers(n,offset,base,int(kind[5:]),blur)
    lo,hi=(.345,.963) if layer else (.39,1.69)
    active=(c>lo)&(c<hi)
    def back(g):
        return v(g*active)
    return c.clip(lo,hi),back


def check(n=40):
    rng=np.random.default_rng(7834)
    q=np.array([[2.,5.1,.9],[12.7,10.9,1.2],[4.6,8.,1.4]])
    f=rng.normal(size=(n,n))
    g=rng.normal(size=q.shape)
    e=1.e-6
    for norm in (False,True):
        u,d=emit(q,n,norm)
        a=emit(q+e*g,n,norm)[0]-emit(q-e*g,n,norm)[0]
        np.testing.assert_allclose((a*f).sum()/(2.*e),(d(f)*g).sum(),rtol=1.e-6)
    for kind,layer in (("layer4",True),("layer6",True),("lens",False),("old",True),("old",False)):
        p=rng.uniform(-.88,.88,size=dimension(kind,layer,n))
        s=rng.normal(size=p.shape)
        trial=lambda u:field(n,u,.74,layer,kind)
        c,d=trial(p)
        a=(trial(p+e*s)[0]-trial(p-e*s)[0])
        np.testing.assert_allclose((a*f).sum()/(2.*e),d(f)@s,rtol=1.e-6)
