"""Verify when no vector of a given length can improve over zero.

The bound uses observable conditional moments of the WHOLE field. The
moment cones for different directions may not be jointly sharp. An upper
bound on the best action needs only simultaneous validity.
"""
import numpy as np

def unit(v):
    d=np.linalg.norm(v,axis=-1,keepdims=True)
    e=np.zeros_like(v)
    e[...,0]=1.
    return np.where(d>1.e-16,v/d.clip(1.e-25),e)

def spectral(G,m):
    if not np.isfinite(G).all()or not np.isfinite(m).all():raise ValueError("non-finite")
    eig,V=np.linalg.eigh((G+G.swapaxes(-1,-2))*.5)
    x=np.einsum("...ji,...j->...i",V,m)
    return eig,V,x

def sphere(eig,x,alpha,beta,iterations=44):
    """Upper and feasible witnesses of max alpha u^T G u + beta m^T u.

    Return coordinates in the eigenbasis. Bisection over the Lagrange
    multiplier above the largest eigenvalue. The hard case spends the
    remaining norm in the top eigenspace. Negative beta is allowed.
    """
    alpha,beta=np.asarray(alpha),np.asarray(beta)
    l=eig*alpha[...,None]
    b=x*(beta*.5)[...,None]
    top=l.max(-1)
    diff=top[...,None]-l
    lo=np.zeros_like(top)
    hi=np.linalg.norm(b,axis=-1)+1.e-13
    for _ in range(iterations):
        g=(hi+lo)*.5
        z=b/(diff+g[...,None])
        norm=(z*z).sum(-1)
        lo,hi=np.where(norm>1,g,lo),np.where(norm>1,hi,g)
    z=b/(diff+hi[...,None])
    # At hard cases z is short. Complete along a maximizer of l.
    mask=np.eye(x.shape[-1])[l.argmax(-1)]
    v=z*(1.-mask)
    peak=np.sqrt((1.-(v*v).sum(-1)).clip(0.,1.))
    sign=np.where((mask*b).sum(-1)<0,-1.,1.)
    u=v+(peak*sign)[...,None]*mask
    upper=top+hi+(z*b).sum(-1)
    primal=((l*u+2.*b)*u).sum(-1)
    return upper,primal,u

def gap(m,s,t):
    # For m < 1, positive iff the pointwise upper gain exceeds g,
    # for t=(E||Y||-g)^2 / E[D]^2. t must use E||Y|| >= g.
    return t*(1.-2.*m+s)-(1.-m)**3

def upper(mean,second,alpha,steps=20):
    """Upper bound on max_u gap(u'm,u'Gu,alpha**2), at threshold gain zero.

    The tangent is to -(1-m)^3. Its slope decreases with m. The slope
    of the maximizing response is monotone, allowing bisection. Any
    number of full inner solves (even a single tangent) yields a bound.
    """
    mean=np.asarray(mean,float)
    scale=np.broadcast_to(np.asarray(alpha,float),mean.shape[:-1])**2
    eig,V,x=spectral(second,mean)
    left=-np.minimum(1.,np.linalg.norm(mean,axis=-1))
    right=-left
    best=left+np.inf
    actual=left-np.inf
    witness=unit(x)
    for _ in range(steps):
        a=(left+right)*.5
        slope=3.*(1.-a)**2
        bias=scale-(1.-a)**3-slope*a
        coeff=slope-2.*scale
        hi,_,u=sphere(eig,x,scale,coeff)
        mu=(x*u).sum(-1)
        s=(u*eig*u).sum(-1)
        value=gap(mu,s,scale)
        best=np.minimum(best,hi+bias)
        witness=np.where((value>actual)[...,None],u,witness)
        actual=np.maximum(actual,value)
        left,right=np.where(mu>a,a,left),np.where(mu>a,right,a)
    return best,actual,np.einsum("...ij,...j->...i",V,witness)

def no_improvement(p,basis=None,steps=18):
    Y=p["weight"]-p["cost"]*p["radius"]
    M,G=p["mean"],p["second"]
    if basis is not None:
        Q=np.asarray(basis,float)
        if not np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1.e-11):raise ValueError("basis")
        M,G=M@Q,Q.T@G@Q
    return upper(M,G,Y/p["weight"],steps)
