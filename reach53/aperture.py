"""Decide how many angular rays need levels and how many need histories.

Observe 27 numbers, choose a block of 48. Every option includes
the exact most recent pair on all of its occupied rays. All six options
are defined on the same per-panel array used for the RIM development test.
"""
import numpy as np
from functools import lru_cache
from .rim_plan import GAPS,CORE,rings,sites,rot
from .frames import transform,frames

NAMES=("Even","Angular","Dense","Back","Long","Old")
N=len(NAMES)
COMMON=27
PRICE=48


def trace(points,times):
    return [(x,y,t)for t in times for x,y in points]


def radial(r,q):
    return tuple(rot((r,t),d)for d in range(4)for t in (-q-1,q))


def orbits(g):
    a=-g-2
    i=GAPS.index(g)
    # 24 complete stations on the nearer square. In each of two orientations
    # project onto three positive tangential offsets and their reflections.
    p=rings(g)
    landmark=p[2][-1]
    es=tuple(v for x,v in p[2][:6]if v>=0)
    ang=tuple(v for x,v in p[3][:6]if v>=0)
    assert es[0]==ang[0]
    # A fourth orbit bridges a sparse arc, not necessarily the corner.
    fill=(1,3,9)[i]
    extra=radial(a,fill)
    outer=radial(-18,0)
    sectors=[radial(a,j)for j in es]+[radial(a,j)for j in ang[1:]]
    return landmark,sectors,extra,outer


@lru_cache(maxsize=3)
def design(g):
    k,(c,m,e,u,v),q,o=orbits(g)
    now=(-1,0)
    mid=(-2,-1,0)
    back=(-4,-3)
    pilot=trace(c+(k,),mid)
    extra=(trace(m+e,mid),trace(u+v,mid),trace(m+e+q,now),
           trace(m+q+o,now),trace(m+e,now)+trace(c,back),
           trace(m+e,now)+trace(m+e,(-4,)))
    assert len(pilot)==COMMON
    all_sites=set(sites())
    choices=[]
    for action,block in enumerate(extra):
        assert len(block)==PRICE
        z=pilot+block
        assert len(set(z))==COMMON+PRICE==75
        assert all(x in all_sites for x in {(i,j)for i,j,t in z})
        assert all(-4<=t<=0 and max(abs(i+.5),abs(j+.5))>=g+1.5 for i,j,t in z)
        assert all((i,j)not in CORE for i,j,t in z)
        if action<2:assert set(z)==set(trace(rings(g)[2+action],mid))
        choices.append(z)
    assert set.intersection(*map(set,choices))==set(pilot)
    return np.asarray(choices)


@lru_cache(maxsize=1)
def contract():
    z=np.stack([design(g)for g in GAPS])
    # The same three scalar readings at the lone landmark in every option.
    # All other stations belong to 8-point D4 orbits, preserved exactly.
    union=sorted({tuple(p)for p in z.reshape(-1,3)})
    code=np.array([union.index(tuple(p))for p in z.reshape(-1,3)]).reshape(z.shape[:-1])
    book=sites()
    address=np.array([(t+4)*len(book)+book.index((x,y))for x,y,t in union])
    return dict(layout=z,index=code,union=np.asarray(union),address=address)


def catalog():
    """Immutable tables. No learned embedding for schedule or site index."""
    z=contract()["layout"].reshape(-1,75,3)
    p=np.stack([chart(row)for row in z])
    q=(np.arange(len(z))[:,None,None],p)
    loc=z[q]
    xy=(loc[...,:2]+.5)@frames().transpose(0,2,1)[None]
    coords=np.concatenate((xy/16.,loc[...,2:]/4.),-1).astype('f')
    return dict(order=p,meta=coords,revert=np.argsort(transform(CORE),axis=-1))


def chart(z):
    # Act on the first 8 and all newly purchased values. A rotated
    # landmark is represented by its actual coordinates.
    code={tuple(v):k for k,v in enumerate(z)}
    rows=[]
    for f in frames():
        p=[]
        for j,(x,y,t)in enumerate(z):
            a,b=(np.array([x,y])+.5)@f-.5
            p.append(code.get((int(a),int(b),t),j))
        assert len(set(p))==75 and np.array_equal(np.sort(p[:27]),np.arange(27))
        rows.append(p)
    return np.asarray(rows)


def available(x):
    q=contract()
    assert x.shape[1:]==(5,len(sites()))
    return x.reshape(len(x),-1)[:,q["address"]]


def start(archive,g):
    public=contract()["index"][GAPS.index(g),0,:COMMON]
    return archive[:,public].copy()


def finish(archive,g,choice,pilot):
    choice=np.asarray(choice)
    assert choice.shape==(len(archive),)and choice.dtype.kind in "iu"
    if np.any(choice<0)or np.any(choice>=N):raise ValueError("unknown action")
    if not np.array_equal(start(archive,g),pilot):raise ValueError("changed pilot")
    paid=contract()["index"][GAPS.index(g),choice,COMMON:]
    more=np.take_along_axis(archive,paid,axis=1)
    return np.concatenate((pilot,more),axis=1)


def make_packet(v,action,g,dt):
    assert v.shape==(len(dt),75)and np.isfinite(v).all()
    return np.column_stack((v,GAPS.index(g)*N+np.broadcast_to(action,len(v)),dt)).astype('f')
