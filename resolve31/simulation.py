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
    y[A.CUT["Mantle2"]]*=.0001
    t=np.ascontiguousarray(y[:,A.I.CORE])
    x=r.normal(size=t.shape)
    x[A.CUT["Mantle2"]]*=.0001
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
    # permutation bug. Distinct aperture errors expose pooling bugs.
    for i in range(D.S):
        for j,k in enumerate(A.METHODS):
            a=x*(.28 if j==0 else .41+r.random()*.22)
            if j==0:
                a[A.GROUPS["DevitoHighSmall"]]*=3.2
            raw=t*(.75+.01*i)+a
            d=dict(deep=sensor(raw),chance=sides,shade=.45+.1*sides,
                   score=logit,confidence=sides*scale[:,None].clip(0.,1.),factor=scale)
            if k in A.STRIP:
                z=.6*y
                z[:,A.I.CORE]=raw
                d["strip"]=sensor(z)
            if k+".network" in A.BARE:
                u=d["deep"]
                d["detail"]=np.column_stack((u,u,u*1.25,u*1.13,np.full((len(u),16),.25)))
            if j==0:
                d["testimony"]=np.column_stack((np.zeros((len(u),8)),np.tile(u,(1,8)))).astype(float)
                # An explicit rank-one candidate. The source response
                # lies on an atom of magnitude one in normalized units.
                norm=np.linalg.norm(u.astype(float),axis=1)
                d["testimony"][:,0]=1.
                d["detail"][:,[65,66,67,68,69,70,71,76]]=[1.,.012,.5,.5,.5,1.,1.e-5,1.]
                d["frame"]=np.zeros((len(u),11,16))
                d["frame"][:,0]=u/norm[:,None]
                d["step"]=np.zeros((len(u),19))
                d["step"][:,0]=norm
                d["z"]=np.zeros((len(u),1),int)
                d["w"]=np.ones((len(u),1))
                d["book"]=np.ones((1,66))
                d["support"]=sides[:,0]
                d["trust"]=sides[:,1]
            yield i,j,d,np.full(5,.63)


def quick():
    A.check()
    assert D.propagation.check()
    y,t,x,refs=setup()
    assert np.array_equal(D.normalize_output(refs["Hold"]),np.zeros((3,len(t),16)))
    v=next(stream(y,t,x,"time"))[2]["deep"]
    a=D.restore(v)
    np.testing.assert_allclose(a[0],a[1],rtol=1.e-6)
    np.testing.assert_allclose(a[0],a[2],rtol=1.e-6)
    check=A.CUT["Periodic"]
    np.testing.assert_allclose(a[0,check],(.75*t+.28*x)[check],rtol=1.e-6)
    z=D.bands(x)
    np.testing.assert_allclose(z[:,-1],D.G.rms(x))
    assert np.linalg.norm(D.bands(np.ones_like(x))[:,1:5])<1.e-10
    assert len(D.groups()["current"])==708 and len(D.groups()["matched"])==92
    assert [len(np.unique(D.units(p)[1])) for p in A.PANELS]==[256,256,264,41,97,103,1,1,1,71,9,5]
    for p,width in zip(A.PANELS[3:],(8,9,9,144,144,576,6,12,24)):
        u=D.units(p)[1].reshape(-1,width)
        expected=D.LAYOUTS if p=="Silicon" else np.arange(len(u))
        assert np.array_equal(u[:,0],expected) and (u==u[:,:1]).all()
    probe=np.random.default_rng(907).normal(size=(D.S,A.N,4))
    for k,p in enumerate(A.PANELS):
        full=D.boot(probe,p,31)
        np.testing.assert_allclose(full[0],probe[:,A.CUT[p]].mean((0,1)),atol=1.e-12)
        if k>=3:
            sub=[q for q in A.GROUPS if q.startswith(p) and q!=p]
            assert len(sub)==[4,6,6,5,5,5,2,2,2][k-3]
            np.testing.assert_allclose(full,np.average([D.boot(probe,v,31) for v in sub],axis=0,
                weights=[len(D.units(v)[1]) for v in sub]),
                                       atol=1.e-12)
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
