"""Exact exterior certificates for stationary second moments.

Rows correspond to interior cells, columns to ordered exterior measurements.
An oriented lead is positive in time. Only antipodal spacetime lags are
equivalent. No mirror or reciprocity assumption in space is used.
"""
from collections import defaultdict
import numpy as np
from . import lag as L


def anti(v):
    x,y,t=map(int,v)
    if (t,x,y)<(0,0,0):return -x,-y,-t
    return x,y,t


def pairs(loc):
    out=defaultdict(list)
    for i,z in enumerate(loc):
        for j,u in enumerate(loc[:i+1]):
            out[anti(z-u)].append((i,j))
    return dict(out)


def cross(core,sites):
    # Keep the coefficient sign consistent with a second minus first lead.
    x=np.asarray(core).reshape(-1,2,3)
    assert np.all(x[:,1]-x[:,0]==[0,0,1])
    assert sites[:,2].max()<x[:,:,2].min()
    out=defaultdict(list)
    for k,p in enumerate(x):
        for z,sign in zip(p,(-1,1)):
            for j,u in enumerate(sites):
                out[anti(z-u)].append((k,j,sign))
    return dict(out)


def contrast(core=L.CORE):
    x=np.asarray(core).reshape(-1,2,3)
    c=defaultdict(lambda:defaultdict(int))
    for i,p in enumerate(x):
        for j,q in enumerate(x[:i+1]):
            for k,z in enumerate(p):
                for m,u in enumerate(q):
                    c[anti(z-u)][i,j]+=1 if k==m else -1
    return {d:[(i,j,v)for (i,j),v in entries.items()if v]
            for d,entries in c.items()if any(entries.values())}


def basis(table,known,n):
    ground=n
    root=list(range(n+1))
    def component(i):
        while i!=root[i]:
            root[i]=root[root[i]]
            i=root[i]
        return i
    for lag,items in table.items():
        if lag in known:continue
        row=defaultdict(list)
        for q,j,v in items:row[q].append((j,v))
        for terms in row.values():
            (a,x),(b,y)=terms if len(terms)==2 else [terms[0],(ground,-terms[0][1])]
            assert 1<=len(terms)<=2 and x==-y
            root[component(a)]=component(b)
    ids=np.array([component(i)for i in range(n)])
    return (ids[:,None]==np.setdiff1d(ids,component(ground))[None,:]).astype(np.int32)


def measure(ix,probes=L.PILOT,core=L.CORE):
    assert len(set(ix))==len(ix) and set(probes)<=set(ix)
    known=pairs(L.GRID[ix])
    target=cross(core,L.GRID[probes])
    cov=contrast(core)
    h=basis(target,known,len(probes))
    a=cov.keys()-known.keys()
    b=target.keys()-known.keys()
    return dict(rank=h.shape[1],active=int(h.sum()),needed=len(target),missing=len(b),
                risk=len(cov),riskMissing=len(a),unionMissing=len(a|b),
                exact=int(not a and not b),independent=len(known))


def missing_matrix(table,known,r,n):
    m=np.zeros((len(table.keys()-known.keys()),r,n),np.int8)
    for v,d in enumerate(sorted(table.keys()-known.keys())):
        for i,j,s in table[d]:m[v,i,j]+=s
    return m.reshape(-1,n)


def geometry(root,dest):
    from . import pilot
    from aperture32 import gaussian as G
    rows=[]
    for k,ix in pilot.designs(root).items():
        for subset,idx in (("front",L.PILOT),("all",ix)):
            m=measure(ix,idx)
            rows.append(dict(design=k,sites=len(np.unique(L.GRID[ix,:2],axis=0)),subset=subset,**m))
    G.save(dest,rows)


def verify(ix,idx):
    known=pairs(L.GRID[ix])
    t=cross(L.CORE,L.GRID[idx])
    h=basis(t,known,len(idx))
    m=missing_matrix(t,known,16,len(idx))
    assert h.shape[1]+(np.linalg.matrix_rank(m.T@m.astype(np.float64)) if len(m)else 0)==len(idx)
    assert not np.any(m@h)
    assert (h.sum(1)<=1).all()
    return h


def witness(ix,idx,d,a=.72):
    # An explicit pair of normalized Gaussian moving averages on Z^3.
    # Compare their finite covariance laws exactly, including the target.
    assert .01<a<1.
    rows=L.GRID[ix]
    assert d not in pairs(rows) and d not in contrast() and d in cross(L.CORE,L.GRID[idx])
    n=len(ix)
    pts=np.r_[rows,L.CORE]
    m=pts[:,None]-pts
    hit=((m==d).all(2)|(m==-np.array(d)).all(2)).astype(float)
    assert not hit[:n,:n].any() and not hit[n:,n:].any()
    b=hit[n+1::2,:n]-hit[n::2,:n]
    assert np.any(b)
    g=b*a/(1.+a*a)
    residual=2.*np.eye(len(b))-g@g.T
    assert np.linalg.eigvalsh(residual).min()>0.
    return g,residual


def test(root):
    from . import pilot
    assert L.test()
    s=pilot.designs(root)
    for k,ix in s.items():
        for idx in (ix,L.PILOT):
            h=verify(ix,idx)
            assert h.shape[1]==measure(ix,idx)["rank"]
    ix=s["fixed"]
    assert measure(ix,ix)["rank"]==0
    assert measure(s["cover25"])["rank"]==16
    g,e=witness(ix,ix,sorted(cross(L.CORE,L.GRID[ix]))[0])
    return {"gain":float(np.sum(g*g)),"risk":float(np.trace(e))}
