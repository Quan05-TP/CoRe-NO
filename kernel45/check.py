"""Postprocessing invariants on artificial outcomes only."""
import numpy as np
from . import reduce as E
from . import protocol as P


def fake(g):
    s=E.SETS[g]
    p=s.A
    n=p.RECORDS
    r=np.random.default_rng(p.BSS+60)
    panels=np.repeat(np.arange(len(p.PANELS)),p.SIZES)
    groups=np.concatenate([np.arange(b)%a for a,b in zip(p.GROUPS,p.SIZES)])
    m=np.stack([panels,groups,r.integers(4,size=n),r.integers(4,size=n)],1)
    order=r.permutation(n)
    y=r.standard_normal((n,16)).astype("f")
    y[:n//20]=0
    result=E.Report(g,m[order],y)
    for i,k in enumerate(P.STATIC):
        result.add(None,k,y*(.1*i))
    arm=None
    for k in P.FIT:
        q=len(P.columns(k))
        plan=r.integers(4,size=(q,n),dtype=np.uint8)
        z=r.standard_normal((q,n,16)).astype("f")
        if k in P.FEATURED:
            plan[1]=plan[0]^1
            for j in range(4):plan[2+j]=j
            plan[6:]=plan[0]
            for j in (0,1):
                z[j]=z[2+plan[j],np.arange(n)]
        d=dict(pred=z,plan=plan,confidence=r.standard_normal((n,2)).astype("f"))
        E.V.check(d,k,n)
        arm=result.fit((0,0),k,d,arm)
        if k==P.PRIMARY:
            d["plan"][1,2]^=2
            try:E.V.check(d,k,n)
            except AssertionError:pass
            else:raise AssertionError("mismatch accepted")
        if k in P.FEATURED[1:]:
            check=result.index.reduce(E.A.rms(z[2+arm,np.arange(n)].astype(float)-y))
            assert np.array_equal(check[0],result.d["cluster"][0,0,result.key[k+".AtEvolve"]])
    for k in p.FEATURED:
        result.add((0,0),k+".AtEvolve",-y)
    for a in result.d.values():
        a[:]=a[0,0].copy()
    E.validate(g,result.d,result.index)
    assert (result.d["decision"][...,8]==p.SIZES).all()
    names=E.names(g)
    assert len(result.complete)==len(names)
    assert len(E.payload(g,result.d))==len(result.d)
    print(g,len(names),E.R.pin(E.schema(g)),flush=True)
    return result


if __name__=="__main__":
    for g in E.SETS:fake(g)
