"""Two directions for retrospective selection of the same four layouts.

The selector cannot access the unpurchased values. The environment is a
finite catalogue of scalar observations indexed by space and time. Costs
include the common readings, and current station identities are public.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from .geometry import GAPS,PRIMARY


@dataclass(frozen=True)
class Node:
    actions:tuple
    points:tuple
    extra:tuple


def view(l):
    return tuple((int(x),int(y),int(t)) for t in l.times()for x,y in l.xy())


@lru_cache(maxsize=3)
def tree(gap):
    assert gap in GAPS
    full=tuple(view(l)for l in PRIMARY if l.gap==gap)
    assert len(full)==4 and all(len(set(u))==75 for u in full)
    def make(options,parent=()):
        shared=set.intersection(*(set(full[j]) for j in options))
        p=tuple(q for q in full[options[0]] if q in shared)
        assert set(parent)<=shared
        return Node(options,p,tuple(q for q in p if q not in parent))
    root=make((0,1,2,3))
    assert len(root.points)==18
    routes={}
    for name,keys,cost in (("space",((0,1),(2,3)),(18,32,25)),
                           ("time",((0,2),(1,3)),(18,9,48))):
        mid=tuple(make(v,root.points) for v in keys)
        end=tuple(make((j,),next(q.points for q in mid if j in q.actions)) for j in range(4))
        for u in mid:
            for j in u.actions:
                branch=(root,u,end[j])
                assert tuple(len(q.extra)for q in branch)==cost
                chain=sum((q.extra for q in branch),())
                assert len(chain)==len(set(chain))==75
                assert set(chain)==set(full[j])
        routes[name]=(mid,end)
    return root,routes


@dataclass(frozen=True)
class Receipt:
    action:np.ndarray
    paid:np.ndarray
    values:np.ndarray
    first:np.ndarray


class Ledger:
    """Simulated archive. A site's identity includes time. Only expose purchased values."""
    def __init__(self,gap,raw,ticks):
        from .cut_plan import SITES
        self.n=len(raw)
        assert raw.shape==(self.n,5,len(SITES))
        assert ticks.shape==(self.n,5)
        self.gap=gap
        self.raw=raw
        self.ticks=ticks
        self.index={(x,y,i-4):i*len(SITES)+s for i in range(5)for s,(x,y) in enumerate(SITES)}
        self.paid=np.zeros((self.n,5*len(SITES)),bool)

    def buy(self,rows,node):
        ix=np.asarray([self.index[q] for q in node.extra])
        if self.paid[np.ix_(rows,ix)].any():raise ValueError("duplicate purchase")
        self.paid[np.ix_(rows,ix)]=True

    def seen(self,rows,node):
        idx=np.asarray([self.index[q]for q in node.points])
        if not self.paid[np.ix_(rows,idx)].all():raise ValueError("unpaid")
        return self.raw.reshape(self.n,-1)[np.ix_(rows,idx)].copy()

    def run(self,decide,route):
        if self.paid.any():raise ValueError("spent")
        top,routes=tree(self.gap)
        mid,end=routes[route]
        all_rows=np.arange(self.n)
        self.buy(all_rows,top)
        def choice(rows,node,index):
            a=np.asarray(decide(self.seen(rows,node),self.ticks[rows].copy(),self.gap,route,index))
            if a.shape!=(len(rows),)or not np.isin(a,[0,1]).all():raise ValueError("binary decision")
            return a.astype(np.int64)
        first=choice(all_rows,top,-1)
        action=np.zeros(self.n,dtype=np.int64)
        for h,p in enumerate(mid):
            rows=np.flatnonzero(first==h)
            if not len(rows):continue
            self.buy(rows,p)
            action[rows]=np.asarray(p.actions)[choice(rows,p,h)]
        values=np.zeros((self.n,75),self.raw.dtype)
        for j,p in enumerate(end):
            rows=np.flatnonzero(action==j)
            if not len(rows):continue
            self.buy(rows,p)
            values[rows]=self.seen(rows,p)
        cost=self.paid.sum(1)
        assert (cost==75).all()
        return Receipt(action,cost,values,first)


def validate_subsets(x):
    """A complete catalogue is training or audit material, never a policy input."""
    assert x.ndim==3 and x.shape[1:]==(4,75)
    return len(x)


@lru_cache(maxsize=15)
def ids(gap,route,index):
    root,paths=tree(gap)
    mid,end=paths[route]
    v=root if index==-1 else mid[index]
    return {j:np.array([end[j].points.index(p)for p in v.points])for j in v.actions}


def branch(x,gap,route,index):
    validate_subsets(x)
    a=[x[:,k,j]for k,j in ids(gap,route,index).items()]
    assert all(np.array_equal(v,a[0])for v in a)
    return a[0]
