"""Disambiguate recoverable fields when the law weights cannot be estimated.

Condition on the same readings throughout. Each model may have a
nondegenerate conditional distribution over all sixteen target cells.
No access to the relative frequencies of these models is assumed.
"""
import numpy as np
from . import radau as R,sphere as S

def support(h,c,steps=64):
    """Primal and dual witnesses of max_{norm(u)<=1} min_j u'h_j-c_j.

    A Frank-Wolfe step on the dual simplex minimizes the exact nonsmooth
    norm along the whole segment. Every iterate provides an independent
    upper bound. Every direction tried provides a lower bound.
    """
    h=np.asarray(h,float)
    c=np.asarray(c,float)
    if h.ndim!=3 or c.shape!=h.shape[:2]:raise ValueError("law shape")
    n,k,d=h.shape
    ids=np.arange(n)
    p=np.full((n,k),1./k)
    lo=-c.max(-1)
    hi=np.full(n,np.inf)
    best_u=np.zeros((n,d))
    best_p=p.copy()
    for _ in range(steps):
        m=np.einsum("nk,nkj->nj",p,h)
        cost=(p*c).sum(1)
        norm=np.linalg.norm(m,axis=-1)
        u=S.unit(m)
        val=(h*u[:,None]).sum(-1)-c
        vertex=val.argmin(1)
        lower=val[ids,vertex]
        upper=norm-cost
        best_p[upper<hi]=p[upper<hi]
        best_u[lower>lo]=u[lower>lo]
        lo,hi=np.maximum(lower,lo),np.minimum(upper,hi)
        # Exact one-dimensional minimization of ||m+t b||-cost-t l.
        b=h[ids,vertex]-m
        l=c[ids,vertex]-cost
        bb=(b*b).sum(-1)
        length=np.sqrt(bb)
        x=(m*b).sum(-1)/bb.clip(1.e-30)
        perp=np.linalg.norm(m-x[:,None]*b,axis=-1)
        inside=bb>l*l
        t=-x+(l/length.clip(1.e-15))*perp/np.sqrt((bb-l*l).clip(1.e-30))
        t=np.where(inside,t.clip(0.,1.),(l>0).astype(float))
        p*=1.-t[:,None]
        p[ids,vertex]+=t
    return lo,hi,best_u,best_p

def tangent(y,w,tol=0.):
    # y [examples,laws,posterior members,cells]
    q=y/np.sqrt(y.shape[-1])
    mag=np.linalg.norm(q,axis=-1)
    # Exact atom accounting requires tol=0.
    if tol!=0.:raise ValueError("atom threshold")
    z=np.divide(q,mag[...,None],out=np.zeros_like(q),where=mag[...,None]>0)
    return (z*w[...,None]).sum(-2),(w*(mag==0)).sum(-1)

def first(y,w,r):
    q=y/np.sqrt(y.shape[-1])
    mag=np.linalg.norm(q,axis=-1)
    b=r[:,None,None]
    d=np.hypot(mag,b)
    return ((q/d[...,None])*w[...,None]).sum(-2),(w*(b/(d+mag))).sum(-1)

def propose(y,w,r,steps=48):
    h,c=first(y,w,r)
    lo,hi,u,p=support(h,c,steps)
    return u,lo*r,hi*r,p

def decide(y,w,radii,steps=32):
    # Include all singleton and minimax directions. Each action's
    # lower gain and upper gain must use the matching radius.
    n,l,b,d=y.shape
    blocks=[]
    for r in radii:
        t=np.full(n,r,float)
        h,c=first(y,w,t)
        lo,hi,u,p=support(h,c,steps)
        # Add singleton and mean directions even if the minimax dual
        # is unresolved. Readout uses only the conditional matrices.
        m=S.unit(h.mean(1))
        v=np.concatenate([S.unit(u)[:,None],m[:,None],S.unit(h)],1)
        law=R.population(y,t[:,None],w)
        bound=R.envelope(law,v[:,None])
        blocks.append((v*r,bound["linear"],bound["lower"],bound["upper"]))
    a=np.concatenate([z[0]for z in blocks],1)*np.sqrt(d)
    linear,low,high=[np.concatenate([z[i]for z in blocks],-1)for i in range(1,4)]
    arms=dict(robust=low.min(1),linear=linear.min(1),flat=low.mean(1),
              single=low.max(1),optimist=high.mean(1))
    out={}
    for key,value in arms.items():
        u=value.argmax(1)
        val=value[np.arange(n),u]
        g=a[np.arange(n),u]
        out[key]=(np.where((val>0.)[:,None],g,0.),val.clip(0.))
    return out
