"""Difference coverage of an exterior spatial/temporal sampling design.

Uses grid coordinates only. The offsets of both leads determine a
signed change. Do not identify a distance class with a vector lag.
"""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from aperture32 import data as D

GRID=D.GRID.astype(np.int64)
PILOT=D.START.copy()
CORE=np.asarray([(i,j,t)for i in range(8,12)for j in range(8,12)for t in (1,2)])
ADDRESS={tuple(v):j for j,v in enumerate(GRID)}
assert len(ADDRESS)==333 and GRID.shape==(333,3)


def ids(coords):
    loc=np.asarray([ADDRESS[tuple(row)]for row in coords])
    assert len(set(loc))==len(loc)==75
    return loc


def requirements(pilot=PILOT):
    z=CORE[:,None]-GRID[pilot]
    q,c=np.unique(z.reshape(-1,3),axis=0,return_counts=True)
    return q,c


def canonical(d,style):
    x,y,t=map(int,d)
    if style=="raw":return x,y,t
    if style=="reflect":return abs(x),abs(y),t
    if style=="isotropic":return x*x+y*y,t
    assert style=="square"
    return min(abs(x),abs(y)),max(abs(x),abs(y)),t


def multiplicity(index,probes,style="raw"):
    loc=GRID[index]
    hist=Counter(canonical(d,style)for d in (loc[:,None]-loc).reshape(-1,3)if d[2]>0)
    target=CORE[:,None]-GRID[probes]
    count=np.asarray([hist[canonical(d,style)]for d in target.reshape(-1,3)])
    return count.reshape(16,2,len(probes))


def report(index,probes=PILOT,style="raw"):
    count=multiplicity(index,probes,style)
    h=count.min(1)
    full=(h>0.).sum()
    lags,number=requirements(probes)
    val=multiplicity(index,probes,style).ravel()
    _,a=np.unique((CORE[:,None]-GRID[probes]).reshape(-1,3),axis=0,return_index=True)
    d=val[a]
    return dict(total=len(val),supported=int((val>0).sum()),pairs=h.size,
                double=int(full),minimum=int(h.min()),mean=float(count.mean()),
                unique=len(lags),known=int((d>0.).sum()),unknown=int((d==0.).sum()),
                minCell=int((h>0.).sum(1).min()),distinctSites=len(np.unique(GRID[index,:2],axis=0)))


def read(root):
    out={}
    for file in ("layouts","tracks"):
        data=json.loads((root/(file+".json")).read_bytes())
        for k,v in data.items():out[k]=ids(v)
    assert np.array_equal(out["fixed"],D.FIXED)
    return out


def test():
    for style in ("raw","square","reflect"):
        x=report(D.FIXED,D.FIXED,style)
        assert x["pairs"]==1200 and x["supported"]==0
    assert report(D.FIXED,PILOT)["known"]==0
    assert report(np.arange(333),PILOT)["minimum"]==6
    assert len(requirements()[0])==288
    assert not np.any(np.all((GRID[:,:2]>=5)&(GRID[:,:2]<15),axis=1))
    return True
