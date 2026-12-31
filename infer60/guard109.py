"""Directional improvement certificates for a finite propagation family.

A row is an observation. A point is one centered, signed spatial
response. All computations below use only candidate values and a
supplied reference. The development harness checks inclusion separately.
"""
from itertools import combinations
import numpy as np

MASS=(.90,.99,1.)
RADII=(0.,.05,.25,.75)


def norm(x):
    return np.sqrt(np.mean(x*x,-1))


def ratio(x,y):
    u,v=np.broadcast_arrays(x,y)
    return np.divide(u,v,out=np.zeros_like(u,dtype=np.float64),where=v>0.)


def sets(prob,mass=MASS):
    """Minimal highest-weight sets. Last set includes even zero masses."""
    order=np.argsort(-prob,axis=-1,kind="stable")
    z=np.take_along_axis(prob,order,axis=-1)
    before=np.cumsum(z,axis=-1)-z
    rank=np.argsort(order,axis=-1)
    prev=np.take_along_axis(before,rank,axis=-1)
    return np.stack([(prev<m)if m<1. else np.ones_like(prev,bool)for m in mass],axis=1)


def project(points,origin,sets):
    """Project many references onto many hulls, reusing affine factors.

    points [batch,vertices,dim], origin [batch,references,dim].
    sets [batch,subsets,vertices]. Projection is by exhaustive face
    search. The returned gap check remains meaningful at degeneracies.
    """
    n,k,d=points.shape
    r=origin.shape[1]
    h=sets.shape[1]
    assert k<=8 and origin.shape==(n,r,d) and sets.shape==(n,h,k)
    assert np.all(sets.any(-1))and sets.dtype==bool
    assert np.isfinite(points).all()and np.isfinite(origin).all()
    dist=np.full((n,h,r),np.inf)
    pos=np.zeros((n,h,r,d))
    for size in range(1,k+1):
        for idx in combinations(range(k),size):
            allowed=sets[:,:,idx].all(-1)
            if not allowed.any():continue
            a=points[:,idx[0],None]
            if size==1:
                row=a
                ok=True
            else:
                # SVD is only on differences between states, independent
                # of every reference. Handle duplicate and collinear fits.
                D=points[:,idx[1:]]-a
                gain=(origin-a)@np.linalg.pinv(D,rcond=1.e-12)
                ok=(gain.min(-1)>=-2.e-10)&(gain.sum(-1)<=1.+2.e-10)
                gain=np.maximum(gain,0.)
                gain/=np.maximum(1.,gain.sum(-1,keepdims=True))
                row=a+gain@D
            err=norm(row-origin)
            eligible=allowed[:,:,None]&(err[:,None]<dist)
            if size>1:eligible &= ok[:,None]
            np.copyto(dist,err[:,None],where=eligible)
            np.copyto(pos,row[:,None],where=eligible[...,None])
    assert np.isfinite(dist).all()
    return pos,dist


def certify(points,origin,sets,pos):
    """Lower and upper support radii for the worst-case improvement."""
    step=pos-origin[:,None]
    delta=norm(step)
    axis=ratio(step,delta[...,None])
    lower=np.full(delta.shape,np.inf)
    for k in range(points.shape[1]):
        h=np.mean(axis*(points[:,None,k,None]-origin[:,None]),-1)
        np.minimum(lower,h,out=lower,where=sets[:,:,None,k])
    low=np.maximum(0.,np.minimum(delta,lower))
    return axis,low,delta


def safe(axis,low,radius):
    return axis*np.maximum(0.,low-radius)[...,None]


def evidence(v):
    fit,held,current,peak,amp=map(lambda k:v[...,k],(3,4,8,14,10))
    cost=(.23*np.log(fit+.000005)+.26*np.log(held+.0004)+.51*np.log(current+.00004)
          -.12*np.log(peak)+.50*np.clip(amp-1.75,0.,4.))
    weight=np.exp(-6.*(cost-cost.min(-1,keepdims=True)))
    return weight/weight.sum(-1,keepdims=True)
