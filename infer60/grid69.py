"""The same two exterior books as H68, indexed on four held-out archives."""
import numpy as np
from . import grid68 as address
from .grid68 import (PROXIES,SHIFTS,CAL,CLOCKS,GAPS,NAMES,TARGET)
from .vault69 import PANELS

HISTORY=MAIN=PANELS
RUNS=dict(Wave=20,Heat=40,Reaction=60,Vortex=30)
SIZE=dict(Wave=(250,128,128),Heat=(250,128,128),Reaction=(101,128,128),Vortex=(201,160,160))
PITCH=dict(Wave=8,Heat=8,Reaction=1,Vortex=1)
GRID=dict(Wave=((60,68),(40,64,88),tuple(range(32,241,16))),
          Heat=((60,68),(40,64,88),tuple(range(32,241,16))),
          Reaction=((60,68),(40,64,88),tuple(range(28,101,8))),
          Vortex=((64,96),(48,80,112),tuple(range(32,193,16))))


def gaps(p):
    assert p in PANELS
    return GAPS


def plans():return [(p,g)for p in PANELS for g in gaps(p)]


def centers(p):return tuple((i,j)for i in GRID[p][0]for j in GRID[p][1])


def tally(p):return RUNS[p]*len(centers(p))*len(GRID[p][2])


def key(p,g):
    assert g in gaps(p)
    return p+"_"+str(g)


def layout(p,g):
    assert g in gaps(p)
    return address.layout("Cavity",g)


def prices(p,g):
    assert g in gaps(p)
    return address.prices("Cavity",g)


def check_addr(p,x):
    t,m,n=SIZE[p]
    assert x.shape[-1]==3 and x.dtype.kind=="i"
    assert np.all(x>=0) and np.all(x<np.array((m,n,t)))


def queries(p,g,center):
    assert center in centers(p)
    z=layout(p,g)
    base=np.array([(*center,t)for t in GRID[p][2]])
    x=z[None]+base[:,None,None]
    y=TARGET[None]+base[:,None]
    check_addr(p,x)
    check_addr(p,y)
    assert not set(map(tuple,x.reshape(-1,3))).intersection(map(tuple,y.reshape(-1,3)))
    return x,y


def source_book(p,g):
    assert g in gaps(p)
    # No target archive information is used to define the supported offsets.
    ref,x,y=address.source_book("Cavity",g)
    assert ref[:,2].max()<min(GRID[p][2])-4
    for i,j in centers(p):check_addr(p,ref+np.array((i,j,0)))
    return ref,x,y


if __name__=="__main__":
    assert list(map(tally,PANELS))==[1680,3360,3600,1980]
    for p,g in plans():
        for c in centers(p):queries(p,g,c)
        assert len(source_book(p,g)[0])=={14:5840,4:4464}[g]
        print(p,g,tally(p),prices(p,g))
