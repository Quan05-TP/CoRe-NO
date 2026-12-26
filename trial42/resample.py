"""Two-way paired bootstrap with panel-specific clustering, no RNG for fixed designs."""
import numpy as np
from . import experiment as A
from span41 import measure as M

HOLD=A.METHODS.index("Hold")
FIRST=9
N=len(A.METHODS)
S=len(A.SEEDS)


def plan():
    rng=np.random.default_rng(A.PAIRED)
    def draw(n):
        return rng.multinomial(n,np.ones(n)/n,size=A.DRAWS)
    seeds=draw(S)
    counts={}
    for k,n in zip(A.PANELS,A.GROUPS):
        if k not in A.groups():continue
        counts[k]=draw(n)
    return seeds,counts


def panel_cube(tables,layout,budget,k):
    # (seed, physical cluster, method). Per-stratum means are additional
    # columns in tables, unrelated to the physical bootstrap.
    if k in A.PANELS:sl=layout.segments[k]
    else:
        j=layout.block+list(layout.extra).index(k)
        sl=slice(j,j+1)
    t=tables["trained"][A.CLOCKS.index(budget),:,:,sl]
    z=tables["static"][None,:,sl]
    return np.ascontiguousarray(np.concatenate([t,np.broadcast_to(z,(S,*z.shape[1:]))],axis=1).transpose(0,2,1))


def raw(x,weights=None,chunk=256):
    s,g,m=x.shape
    assert s==8 and m==N
    r=np.empty((FIRST+(0 if weights is None else A.DRAWS),N),dtype=float)
    r[1:FIRST]=x.mean(1)
    r[0]=r[1:FIRST].mean(0)
    if weights is not None:
        rows=x.reshape(s*g,m)
        a,b=weights
        assert a.shape==(A.DRAWS,s) and b.shape==(A.DRAWS,g)
        for j in range(0,A.DRAWS,chunk):
            w=a[j:j+chunk,:,None]*b[j:j+chunk,None,:]
            flat=w.reshape(-1,s*g).astype(float)
            r[FIRST+j:FIRST+j+len(flat)]=(flat@rows)/(s*g)
    return r


def normalize(rows):
    return M.ratio(rows,rows[:,HOLD:HOLD+1])


def gain(a,b):
    return (1.-M.ratio(a,b))*100.


def intervals(v):
    # A ratio that is undefined in even one draw has no declared bound.
    if len(v)==FIRST:return np.full((2,*v.shape[1:]),np.nan)
    assert len(v)==FIRST+A.DRAWS
    return np.percentile(v[FIRST:],[2.5,97.5],axis=0)


def point(v):
    lo,hi=intervals(v)
    minseed,maxseed=v[1:FIRST].min(axis=0),v[1:FIRST].max(axis=0)
    return dict(gain=v[0],lo=lo,hi=hi,wins=(v[1:FIRST]>0.).sum(axis=0),
         worst=minseed,best=maxseed,stable=(lo>0.)&(minseed>0.))


def aggregate(rows,weights):
    assert set(weights)<=set(rows) and abs(sum(weights.values())-1.)<1.e-12
    r=None
    for k,w in weights.items():
        if r is None:r=w*rows[k]
        else:r+=w*rows[k]
    return r


def minima(rows):
    out={}
    leaders={}
    for group,pool in A.POOLS.items():
        # Select again on the point, on each individual seed and inside
        # every resample. A comparator with undefined normalized risk
        # leaves this minimum undefined.
        indices=[A.METHODS.index(k)for k in pool]
        out[group]=rows[:,indices].min(1)
        leaders[group]=pool[int(rows[0,indices].argmin())]if np.isfinite(out[group][0])else ""
    return out,leaders


def omit(x):
    # Average each retained cluster equally, all seeds. Explicit summation
    # avoids subtractive cancellation for a single very large observation.
    v=x.mean(axis=0)
    assert len(v)>1
    return normalize(np.stack([np.delete(v,i,axis=0).mean(0)for i in range(len(v))]))


def test():
    s,d=plan()
    assert all(d[k].shape==(A.DRAWS,n)for k,n in zip(A.PANELS,A.GROUPS))
    assert set(d)==set(A.groups())and np.all(s.sum(1)==S)
    g=A.GROUPS[1]
    b=d[A.PANELS[1]]
    assert np.all(b.sum(1)==g)
    rng=np.random.default_rng(993)
    u=rng.exponential(size=(S,g,N))
    u[:,:,HOLD]=rng.random((1,g))
    r=raw(u,(s,b))
    np.testing.assert_allclose(r[1:FIRST],u.mean(1))
    q=normalize(r)
    for j in (0,9,321,1567,9999):
        v=u[np.repeat(np.arange(S),s[j])][:,np.repeat(np.arange(g),b[j])]
        np.testing.assert_allclose(v.mean((0,1)),r[j+FIRST])
    z=omit(u)
    np.testing.assert_allclose(z[5],normalize(np.delete(u,5,axis=1).mean((0,1))[None])[0])
    assert np.all(q[:,HOLD]==1.)
    assert not point(np.ones(9))["stable"]
    assert point(np.ones(10009))["stable"]
    assert np.isnan(gain(0.,0.))
    assert np.isnan(intervals(np.r_[np.ones(10008),np.nan])).all()
    return True
