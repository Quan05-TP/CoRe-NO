"""Exact ranks for oriented lags of the change and the input filter."""
import numpy as np
from .geometry import LAYOUTS,CORE,points


def canonical(a,b):
    t=tuple(int(x-y)for x,y in zip(a,b))
    return max(t,tuple(-v for v in t))


def table(layout,h):
    a=[(*p,t)for t in (-2,-1,0)for p in points(layout)]
    d={canonical(p,v)for p in a for v in a}
    by={}
    yy={}
    for i,q in enumerate(CORE):
        for t,sign in ((h,1),(h-1,-1)):
            b=(*q,t)
            for j,p in enumerate(a):
                z=canonical(b,p)
                if z not in d:by.setdefault(z,np.zeros((16,75),int))[i,j]+=sign
            for j,r in enumerate(CORE):
                for s,v in ((h,1),(h-1,-1)):
                    z=canonical(b,(*r,s))
                    if z not in d:yy.setdefault(z,np.zeros((16,16),int))[i,j]+=sign*v
    rows=[r for v in by.values()for r in v if r.any()]
    missing=sum(bool(x.any())for x in yy.values())
    # For each new lag impose all 16 contrasts. Work exactly over
    # rational entries by eliminating a row only once per pivot.
    from fractions import Fraction
    pivots={}
    for row in rows:
        v={int(j):Fraction(int(row[j]))for j in np.flatnonzero(row)}
        while v:
            j=min(v)
            if j not in pivots:
                h0=v[j]
                pivots[j]={k:x/h0 for k,x in v.items()}
                break
            t=v[j]
            for k,x in pivots[j].items():
                v[k]=v.get(k,0)-t*x
                if v[k]==0:del v[k]
    good=[]
    for k in sorted(set(range(75))-set(pivots)):
        w=[0]*75
        w[k]=1
        for j in sorted(pivots,reverse=True):
            w[j]=-sum(v*w[t]for t,v in pivots[j].items()if t!=j)
        good.append({j for j,v in enumerate(w)if v})
        b=np.asarray(w,float)
        assert all(np.max(np.abs(x@b))<1.e-12 for x in by.values())
    if rows:assert len(good)==75-np.linalg.matrix_rank(np.stack(rows))
    return dict(layout=layout,delay=h,unknown=sum(bool(x.any())for x in by.values()),
            unexplained=missing,dimension=len(good),supported=len(set().union(*good)),
            levels=[sum(1 for j in range(25*i,25*i+25)if any(j in b for b in good))for i in range(3)])


if __name__=="__main__":
    for layout in LAYOUTS:
        for delay in range(3):print(table(layout,delay))
