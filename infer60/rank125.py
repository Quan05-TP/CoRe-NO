"""Rank and a pair of indistinguishable laws for missing spatial offsets.

We audit the *population* stationary second-moment map. Each column is
one unobserved even displacement, after projecting away nuisance levels.
The example is an actual stationary random field, not just a covariance
matrix on a fixed set.
"""
from pathlib import Path
import sys,numpy as np
from . import cov79 as cv,shell75 as shell,layout74 as l
from .passage import difference
from .registry import table


def ident(v,kind):
    if kind=="directed":return tuple(v)
    if kind=="scalar":return min(tuple(v),tuple(-v))
    if kind=="square":return tuple(sorted(abs(u)for u in v))
    if kind=="radial":return int(v@v)
    raise ValueError(kind)


def operators(g,m,kind):
    core=np.array(l.CORE)
    query=shell.sensor(g,0)[0]
    if m>0:measure=cv.offsets(g)[0][:m]
    else:measure=query[:9]
    dst=core[:,None,:]-query[None]
    active={ident(t,kind)for t in (measure[:,None,:]-measure[None]).reshape(-1,2)}
    grid=[ident(t,kind)for t in dst.reshape(-1,2)]
    missing=sorted(set(grid)-active)
    cover=sum(1 for t in grid if t in active)
    rank=0
    highest=0.
    which=""
    if missing:
        Q=difference(33)
        P=np.eye(16)-1./16.
        bank=np.array([[t==v for t in grid]for v in missing],dtype="d").reshape(-1,16,33)
        # e.g., (observed at x, queried at x+r) is allowed to have
        # a distinct value at each oriented lag for two different fields.
        stack=P@bank@Q.T
        basis=stack.reshape(len(stack),-1)
        sigma=np.linalg.svd(basis,compute_uv=False)
        rank=int(np.sum(sigma>1.e-9))
        leverage=(basis*basis).sum(1)
        k=leverage.argmax()
        highest=leverage[k]
        which=str(missing[k])
    return dict(gap=g,sites=len(measure),mode=kind,covered=cover,needed=len(grid),
                unique=len(set(grid)),missing=len(missing),contrast_rank=rank,
                peak=highest,offset=which)


def witness(g):
    p=np.array(l.CORE)
    x=shell.sensor(g,0)[0]
    D={ident(a-b,"scalar")for a in x for b in x}
    offsets=sorted({ident(a-b,"scalar")for a in p for b in x}-D)
    def block(u,v,k):
        d=u[:,None,:]-v[None]
        return ((d==k).all(-1)|(d==-np.asarray(k)).all(-1)).astype("d")
    H=difference(33)
    P=np.eye(16)-1./16.
    def score(k):return np.sum((P@block(p,x,k)@H.T)**2)
    # Exclude short displacements inside the patch as well. Orient all
    # coefficients with the same lexicographic rule.
    v=max((k for k in offsets if not block(p,p,k).any()),key=score)
    assert score(v)>0. and not block(x,x,v).any()
    amp=.48
    q=P@block(p,x,v)@H.T*amp
    w=np.vstack((x,p))
    pair=block(w,w,v)
    assert not np.diag(pair).any()
    # k(h) = 1_{h=0} +/- amp 1_{h=+/-v}, with spectral density
    # 1 +/- 2 amp cos(v.omega). Convolution of a white field also works.
    for sign in (-1,1):
        C=np.eye(len(w))+sign*amp*pair
        assert np.linalg.eigvalsh(C).min()>=1.-2.*amp-1.e-12
        np.testing.assert_allclose(C[:33,:33],np.eye(33))
        np.testing.assert_allclose(C[33:,33:],np.eye(16))
        np.testing.assert_allclose(P@C[33:,:33]@H.T,sign*q)
    return dict(gap=g,x=v[0],y=v[1],coefficient=amp,rank=np.linalg.matrix_rank(q),
                excess=np.sum(q*q)/16.,base=15./16.,oracle=(15.-np.sum(q*q))/16.)


def run(root):
    rows=[operators(g,m,k)for g in (14,4)for m in (-1,33,81,97)
          for k in ("directed","scalar","square","radial")]
    assert all(v["missing"]==0 for v in rows if v["sites"]==97)
    assert all(v["contrast_rank"]>0 for v in rows if v["sites"]==33)
    table(root/"rank.csv",rows)
    vals=[witness(g)for g in (14,4)]
    table(root/"witness.csv",vals)
    for r in rows:
        if r["sites"]in(33,81):print(*[r[k]for k in ("gap","sites","mode","covered","missing","contrast_rank")],flush=True)
    print(vals,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
