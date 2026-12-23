"""Two-sided envelopes for joint signed response decisions with shared radius.

RMS geometry is Euclidean after dividing every vector by sqrt(number of cells).
The distributional argument uses a length-weighted measure supported on
[-1,1]. It does not assume a Gaussian forecast or independent modes.
"""
import numpy as np

def gauss_bounds(mu,second):
    """Minimum and maximum E sqrt(1-Z) among laws on [-1,1].

    Returns both extremizers as the parameter pairs (interior atom, mass
    at that atom). The other mass is at +1 for the minimum and -1 for
    the maximum. Limits at m=+1, -1 are evaluated without 0/0.
    """
    m,s=np.broadcast_arrays(np.asarray(mu,float),np.asarray(second,float))
    if (not np.isfinite(m+s).all()or np.any(abs(m)>1.+1.e-11)
           or np.any(s<m*m-1.e-11)or np.any(s>1.+1.e-11)):
        raise ValueError("two moments outside the cone")
    m=np.clip(m,-1.,1.)
    s=np.clip(s,m*m,1.)
    def rule(k):
        # endpoint k in {-1,+1}, and one remaining atom b.
        d=(1.-k*m)
        q=np.divide(1.-s,d,out=np.zeros_like(d),where=d>0)
        b=np.clip(k*(q-1),-1.,1.)
        den=1.-k*b
        w=np.clip(np.divide(d,den,out=np.zeros_like(d),where=den>0),0.,1.)
        v=(1.-w)*np.sqrt(1.-k)+w*np.sqrt((1.-b).clip(0.))
        return v,b,w
    return rule(1),rule(-1)

def population(y,r,w=None):
    # Last two axes are posterior members and physical cells.
    y=np.asarray(y,float)
    n,d=y.shape[-2:]
    if not np.isfinite(y).all():raise ValueError("targets")
    if w is None:w=np.ones(y.shape[:-1])/n
    w=np.broadcast_to(np.asarray(w,float),y.shape[:-1])
    if np.any(w<0.)or not np.allclose(w.sum(-1),1.,rtol=1.e-12,atol=1.e-12):
        raise ValueError("posterior weights")
    r=np.broadcast_to(np.asarray(r,float),y.shape[:-2])
    if np.any(r<=0.)or not np.isfinite(r).all():raise ValueError("radius")
    q=y/np.sqrt(d)
    a=np.linalg.norm(q,axis=-1)
    D=np.hypot(a,r[...,None])
    z=(q/D[...,None])*(2.*r[...,None]/D)[...,None]
    W=np.sum(w*D,axis=-1)
    cost=np.sum(w*(r[...,None]/D)/(1.+a/D),axis=-1)
    ell=w*D/W[...,None]
    g=np.einsum("...n,...ni->...i",ell,z)
    G=np.einsum("...n,...ni,...nj->...ij",ell,z,z)
    return dict(weight=W,cost=cost,radius=r,mean=g,second=G)

def envelope(p,u):
    # u consists of any number of unit directions in Euclidean coordinates.
    u=np.asarray(u,float)
    if not np.allclose((u*u).sum(-1),1.,rtol=1.e-11,atol=1.e-11):raise ValueError("unit direction")
    m=np.einsum("...ji,...i->...j",u,p["mean"])
    s=np.einsum("...ji,...ik,...jk->...j",u,p["second"],u)
    low,high=gauss_bounds(m,s)
    W=p["weight"][...,None]
    penalty=(p["cost"]*p["radius"])[...,None]
    center=W*(m*.5)-penalty
    # Listed gain bounds, not error bounds. The older pair follows from
    # (1-sqrt(1-z)-z/2)/z^2 = 1/[2(1+sqrt(1-z))^2].
    return dict(lower=W*(1.-high[0])-penalty,upper=W*(1.-low[0])-penalty,
            second_low=center+W*s/(2.*(1.+np.sqrt(2.))**2),
            second_high=center+W*s*.5,linear=center,
            jensen=W*(1.-np.sqrt((1.-m).clip(0.)))-penalty,
            mean=m,raw=s)

def actual(y,r,w,u):
    d=y.shape[-1]
    Y=y/np.sqrt(d)
    t=np.linalg.norm(Y,axis=-1)
    a=np.asarray(r)[...,None,None]*u
    e=np.linalg.norm(Y[...,None,:,:]-a[...,None,:],axis=-1)
    return np.sum((t[...,None,:]-e)*w[...,None,:],-1)

def directions(p):
    """Signed gradient, eigenvectors and a curvature-weighted direction."""
    m=p["mean"]
    G=p["second"]
    val,vec=np.linalg.eigh(G)
    def norm(u):
        n=np.linalg.norm(u,axis=-1,keepdims=True)
        e=np.zeros_like(u)
        e[...,0]=1.
        return np.where(n>0.,u/n.clip(1.e-30),e)
    u=norm(m)
    scale=np.einsum("...ij,...j->...i",G,u)
    turn=norm(m+.5*scale)
    common=np.full_like(m,m.shape[-1]**-.5)
    small=norm(m-m.mean(-1,keepdims=True))
    v=np.stack([u,turn,common,small],-2)
    t=vec.swapaxes(-1,-2)
    return np.concatenate([v,-v,t,-t],-2)
