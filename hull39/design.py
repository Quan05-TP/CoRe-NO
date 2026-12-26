"""Exact fixed-schedule experiment design on finite sets of physical alternatives.

The forward table has rows of noiseless readings at exterior coordinates
and rows of residuals relative to a *common* baseline. Labels remain
in a source library, inclusion of the actual system is an assumption.
"""
from typing import NamedTuple
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
from . import action


class Case(NamedTuple):
    x: np.ndarray   # alternatives times measurements
    y: np.ndarray   # alternatives times entries in target
    err: np.ndarray  # scalar or one error tolerance per reading


class Conflict(NamedTuple):
    group: int
    indices: tuple
    upper: float
    separators: np.ndarray


def check(case):
    x,y,r=case
    assert len(x)==len(y) and x.ndim==y.ndim==2 and min(x.shape)>0
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.array(r).shape in ((),(x.shape[1],))
    assert np.isfinite(r).all() and np.min(r)>=0.


def boxes(case,ids):
    x,y,r=case
    if not len(ids):return np.ones((len(y),len(y)),bool)
    v=x[:,ids]
    tol=np.broadcast_to(np.asarray(r,float),(x.shape[1],))[ids]
    # Avoid allocating the entire (rows, rows, features) tensor in
    # larger libraries. Use the defining comparison for closed intervals.
    ok=np.ones((len(v),len(v)),bool)
    for a,t in zip(v.T,tol):
        ok&=np.abs(a[:,None]-a[None,:])<=2.*t
    return ok


def cliques(ok):
    """Yield all maximal cliques. With box noise each admits a common record."""
    assert ok.shape==(len(ok),len(ok)) and (ok.T==ok).all() and ok.diagonal().all()
    neighbors=[set(np.flatnonzero(row))-{j}for j,row in enumerate(ok)]
    def visit(chosen,left,skip):
        if not left:
            if not skip:yield np.array(sorted(chosen),int)
            return
        pivot=max(sorted(left|skip),key=lambda v:len(left&neighbors[v]))
        for v in sorted(left-neighbors[pivot]):
            yield from visit(chosen+[v],left&neighbors[v],skip&neighbors[v])
            left.remove(v)
            skip.add(v)
    yield from visit([],set(range(len(ok))),set())


def controller(case,ids,record,metric="relative"):
    """No target argument. Return None on a detected coverage failure."""
    check(case)
    x,y,r=case
    ix=np.asarray(ids,int)
    assert ix.ndim==1 and len(np.unique(ix))==len(ix) and np.all((ix>=0)&(ix<x.shape[1]))
    z=np.asarray(record,float)
    assert z.shape==(len(ix),) and np.isfinite(z).all()
    e=np.broadcast_to(np.asarray(r,float),(x.shape[1],))[ix]
    valid=np.flatnonzero((np.abs(x[:,ix]-z)<=e).all(1))
    if not len(valid):return None
    f={"relative":action.relative,"absolute":action.absolute}[metric]
    return valid,f(y[valid])


def verify(cases,ids,beta,metric="relative",tol=2.e-9):
    """Certify a schedule or produce one blocker per violating maximal clique.

    beta is the minimum *squared* RMS improvement in fraction for
    relative, and in squared physical units for absolute.
    """
    assert 0.<beta and (metric!="relative" or beta<=1.)
    f={"relative":action.relative,"absolute":action.absolute}[metric]
    failures=[]
    floor=np.inf
    for j,case in enumerate(cases):
        check(case)
        for group in cliques(boxes(case,ids)):
            b=f(case.y[group])
            floor=min(floor,b.lo)
            if b.lo>=beta-tol:continue
            if b.hi>=beta-tol:raise ArithmeticError("unresolved tolerance")
            support=group[b.indices]
            span=np.ptp(case.x[support],axis=0)
            split=np.flatnonzero(span>2.*case.err)
            # The dual mixture is an infeasibility proof on its support.
            assert len(support)<=case.y.shape[1]+1 and not set(ids).intersection(split)
            failures.append(Conflict(j,tuple(map(int,support)),b.hi,split))
    return floor,failures


def optimize(n,cuts,required=(),allowed=None,sites=None,limit=None,price=None,readings=None):
    """Minimum-cost exact hitting set via SciPy's mixed integer solver.

    None indicates infeasibility. Include a binary variable for each
    open physical site if distinct-site cost is constrained.
    """
    assert n>0
    if price is None:price=np.ones(n)
    assert np.asarray(price).shape==(n,) and np.min(price)>0. and np.isfinite(price).all()
    if sites is not None:
        assert len(sites)==n and limit is not None
        names,loc=np.unique(sites,axis=0,return_inverse=True)
        count=len(names)
    else:
        assert limit is None
        count=0
    low=np.zeros(n+count)
    low[list(required)]=1.
    high=np.ones(n+count)
    if allowed is not None:high[:n]=0.;high[list(allowed)]=1.
    if np.any(low>high):return None
    i,j,v,rhs=[],[],[],[]
    def constraint(cols,values,b):
        i.extend([len(rhs)]*len(cols))
        j.extend(cols);v.extend(values);rhs.append(b)
    for u in cuts:
        if not len(u):return None
        constraint(u,[1.]*len(u),1.)
    if readings is not None:
        assert isinstance(readings,int) and 0<readings<=n
        constraint(list(range(n)),[1.]*n,float(readings))
        constraint(list(range(n)),[-1.]*n,-float(readings))
    if count:
        for k in range(n):constraint([k,n+int(loc[k])],[-1.,1.],0.)
        constraint(list(range(n,n+count)),[-1.]*count,-float(limit))
    cost=np.r_[np.asarray(price),np.zeros(count)]
    a=csr_matrix((v,(i,j)),shape=(len(rhs),len(low)))
    res=milp(cost,integrality=np.ones_like(low),bounds=Bounds(low,high),
             constraints=LinearConstraint(a,rhs,np.inf),options=dict(mip_rel_gap=0.))
    if res.status==2:return None
    if not res.success:raise ArithmeticError(res.message)
    sol=np.rint(res.x)
    assert np.abs(sol-res.x).max()<1.e-6
    assert np.all(a@sol>=np.array(rhs)-1.e-8)
    assert (sol>=low).all() and (sol<=high).all()
    assert abs(cost@sol-res.fun)<1.e-6
    return np.flatnonzero(sol[:n])


def design(cases,beta,metric="relative",maxrounds=200,**opts):
    """Constraint generation. Return (indices or None, cuts, history)."""
    n=cases[0].x.shape[1]
    assert all(h.x.shape[1]==n for h in cases)
    cuts={}
    history=[]
    for _ in range(maxrounds):
        ids=optimize(n,cuts,**opts)
        if ids is None:return None,cuts,history
        floor,bad=verify(cases,ids,beta,metric=metric)
        history.append((len(ids),floor,len(bad)))
        if not bad:return ids,cuts,history
        for c in bad:
            key=tuple(c.separators.tolist())
            cuts[key]=c
    raise RuntimeError("no proof within limit")


def test():
    from itertools import combinations
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        # Pairwise adequacy is not transitive. Splitting the entire
        # triple suffices even though a pair is still unresolved.
        tri=np.array([[1.,0.],[-.5,np.sqrt(.75)],[-.5,-np.sqrt(.75)]])
        x=np.array([[0.,0.,1.],[1.,3.,1.],[2.,0.,5.]])
        h=Case(x,tri,1.)
        assert np.all(boxes(h,[0]))
        for c in combinations(range(3),2):
            assert abs(action.relative(tri[list(c)]).lo-.25)<1.e-9
        assert len(verify([h],[],.2)[1])==1
        assert design([h],.2,allowed=[0])[0] is None
        ids,cuts,history=design([h],.2,price=[.5,1.,2.])
        assert ids.tolist()==[1] and (1,2)in cuts
        assert design([h],.26)[0].tolist()==[1,2]
        assert design([h],.26,sites=np.array([0,1,2]),limit=1)[0] is None
        assert len(design([h],.26,sites=np.array([0,1,1]),limit=1)[0])==2
        assert controller(h,[1],[1.5])is None
        assert np.isclose(controller(h,[1],[0.])[1].lo,.25)
        assert len(list(cliques(boxes(h,[0]))))==1
        assert design([h],.26,readings=1)[0] is None
        assert design([h],.1,readings=2,price=[1.,1.,3.])[0].tolist()==[0,1]
        rng=np.random.default_rng(39254)
        for j in range(32):
            dim=5+j%3
            cases=[]
            for _ in range(2):
                y=rng.normal(size=(5,3))
                x=rng.integers(0,7,(5,dim))
                r=rng.integers(0,3,dim).astype(float)
                cases.append(Case(x,y,r))
            opts=dict(required=[0],sites=np.arange(dim)//2,limit=2+j%2)
            metric=("absolute","relative")[j%2]
            ids,cuts,hist=design(cases,.12,metric,**opts)
            # Compare independently to all schedules and all candidate subsets.
            best=np.inf
            for size in range(1,dim+1):
                for sel in combinations(range(dim),size):
                    if 0 not in sel or len(set(np.array(sel)//2))>opts["limit"]:continue
                    if verify(cases,list(sel),.12,metric)[1]:continue
                    best=size;break
                if np.isfinite(best):break
            assert (ids is None and not np.isfinite(best))or(ids is not None and len(ids)==best)
            a=boxes(cases[0],[0,2])
            got={tuple(g)for g in cliques(a)}
            allgood=[u for l in range(1,len(a)+1)for u in combinations(range(len(a)),l)
                     if a[np.ix_(u,u)].all()]
            want={u for u in allgood if not any(set(u)<set(v)for v in allgood)}
            assert got==want
        print("verified non-pair conflicts, costs, closed intervals, infeasibility and 32 exhaustive designs")


if __name__=="__main__":test()
