"""Dry run on generated trajectories with known changes of units and risk."""
import sys
from pathlib import Path
import numpy as np
from . import score as D
A=D.A


def setup():
    r=np.random.default_rng(756449)
    y=r.normal(size=(A.N,160))
    y*=np.exp(r.normal(size=(A.N,1))*.4)
    y[A.CUT["PIV"]]*=.0001
    t=np.ascontiguousarray(y[:,A.I.CORE])
    x=r.normal(size=t.shape)
    x[A.CUT["PIV"]]*=.0001
    pack=lambda v:np.vstack([v*a for a,b in A.UNITS])
    refs={k:pack(.44*t+.58*x) for k in A.R.REF}
    refs["Hold"]=np.zeros_like(refs["Hold"])
    return y,t,x,refs


def stream(y,t,x,clock):
    r=np.random.default_rng(389422)
    ix=np.argsort(A.RESTORE)
    def sensor(z):
        return np.vstack([z*a for a,b in A.UNITS])[ix].astype("f4")
    sides=r.uniform(.4,.9,size=(A.COUNT,5))
    logit=r.normal(size=A.COUNT)
    scale=r.uniform(.8,1.3,size=A.COUNT)
    # Identical forecast errors up to scale will expose an inverse
    # permutation bug. Distinct PIV shot errors expose pooling bugs.
    for i in range(D.S):
        for j,k in enumerate(A.METHODS):
            a=x*(.28 if j==0 else .41+r.random()*.22)
            if j==0:
                a[A.GROUPS[D.PIV[0]]]*=3.2
            raw=t*(.75+.01*i)+a
            d=dict(deep=sensor(raw),chance=sides,shade=.45+.1*sides,
                   score=logit,confidence=sides*scale[:,None].clip(0.,1.),factor=scale)
            if k in A.STRIP:
                z=.6*y
                z[:,A.I.CORE]=raw
                d["strip"]=sensor(z)
            if j==0:
                u=d["deep"]
                d["detail"]=np.column_stack((u,u,u*1.25,u*1.13,np.full((len(u),16),.25)))
            yield i,j,d,np.full(5,.63)


def quick():
    A.check()
    y,t,x,refs=setup()
    assert np.array_equal(D.normalize_output(refs["Hold"]),np.zeros((3,len(t),16)))
    v=next(stream(y,t,x,"time"))[2]["deep"]
    a=D.restore(v)
    np.testing.assert_allclose(a[0],a[1],rtol=1.e-6)
    np.testing.assert_allclose(a[0],a[2],rtol=1.e-6)
    check=A.CUT["Maze"]
    np.testing.assert_allclose(a[0,check],(.75*t+.28*x)[check],rtol=1.e-6)
    z=D.bands(x)
    np.testing.assert_allclose(z[:,-1],D.G.rms(x))
    assert np.linalg.norm(D.bands(np.ones_like(x))[:,1:5])<1.e-10
    assert len(D.groups()["current"])==138 and len(D.groups()["matched"])==132
    print("order, scale, spectrum, rival sets checked",flush=True)


def run(dest,draws):
    quick()
    y,t,x,refs=setup()
    pairs=((b,refs,stream(y,t,x,b)) for b in A.P.CLOCKS)
    receipt=D.evaluate(pairs,dest,"f"*64,"a"*64,"8"*64,y,draws)
    assert A.H.checksum(dest/"manifest.json")==receipt
    print(receipt,flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        quick()
    else:
        run(Path(sys.argv[1]),int(sys.argv[2]))
