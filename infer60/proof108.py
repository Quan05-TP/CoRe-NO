"""Small exact checks independent of the reserved target files."""
from pathlib import Path
from unittest.mock import patch
import numpy as np,sys
from . import estimate108 as e,reduce108 as r
s=r.s


def algebra():
    gen=np.random.default_rng(427)
    x=gen.normal(size=(9,3,4,16))
    z=r.lengths(x)
    np.testing.assert_allclose(z[:,:,0]**2+z[:,:,2]**2,z[:,:,1]**2,atol=1e-12)
    y=gen.normal(size=(128,2,16))
    alt=np.stack((y,y[:,::-1],(y[:,0:1]+y[:,1:])/2+np.zeros_like(y),0*y),axis=2)
    num,den=r.pairnum(alt,y)
    v=r.div(num.sum(0),den.sum(0)[:,None])
    lower=den[:,3].sum()/den[:,0].sum()
    np.testing.assert_allclose(v[:5],[[0,2*lower,lower,1.],[2*lower,0,lower,1.],
         [lower,lower,0.,0.],[0.,2.,1.,1.],[1.,-1.,0.,0.]],atol=1.e-12)
    assert np.isnan(r.div(0.,0.))
    a=gen.uniform(size=(10,8,9))
    b=gen.uniform(size=10)
    c=np.arange(10)%4
    x,d=e.collapse(a,b,c)
    w=e.counts(gen,90,len(d))
    v=e.counts(gen,90,8)
    z=e.sample(x,d,w,v)
    for j in range(len(w)):
        m=np.repeat(np.arange(len(c)),w[j,c].astype(int))
        u=np.repeat(np.arange(8),v[j].astype(int))
        np.testing.assert_allclose(z[j],a[m][:,u].sum((0,1))/b[m].sum()/8.,rtol=1.e-12)
    assert e.bounds(np.array([0.,1.,2.,np.nan]))["missing"]==1
    assert np.isnan(e.sample(x,d*0,w,v)).all()
    np.testing.assert_allclose(e.aggregations()["Five"],[.2,.1,.2,.2,.1,.2])
    np.testing.assert_allclose(e.aggregations()["Four"],[.25,1/12,.25,1/12,1/12,.25])


def mimic(names):
    doc=dict(readers=names)
    gen=np.random.default_rng(42)
    n,t=9,3
    y=gen.normal(size=(n,t,16))
    rows=[dict(run=i//3,cluster=i//6,alt=i//2,ticks=[28,36,44])for i in range(n)]
    vals=gen.normal(size=(n,t,len(names),16))
    diag=gen.uniform(size=(n,t,42))
    diag[...,31]=np.resize([0.,.01,.1,.5,.9,1.],(n,t))
    vals[:,:,names.index("Zero")]=0.
    vals[:,:,names.index(s.MAIN)]=y
    vals[:,:,names.index(s.DUPLICATE)]=y
    def sim(*args):
        for i in range(8):
            for j in range(3):yield i,j,vals,diag
    row=("public","dummy14",14,n,t,"NA")
    with patch.object(r,"verify",return_value=(dict(runs=rows),y,y+.1)),patch.object(r,"pred",sim):
        a=r.public(None,doc,row)
    for k in ("num","num64","den","den64","diag","watch"):assert np.isfinite(a[k]).all()
    assert (a["num"][:,:,:,:,names.index(s.MAIN)]==0.).all()
    panels=[a]*6
    trial=e.five(panels,names,14)
    assert sum(v["n"] for v in trial["gate"])==n*t*6
    assert len(trial["errors"])==9*9*len(names)
    comp=e.bootstrap(panels,names,e.CONFIGS[0],reps=441)
    assert e.passing(comp)["passes"]
    # A tie does not count. A system envelope cannot exceed the best
    # common method. Construct an exact counterexample to the converse.
    alternative=[dict(num=a["num"].copy(),den=a["den"],cluster=a["cluster"])for _ in range(6)]
    for j,v in enumerate(alternative):
        v["num"][...,j]=0.
    q=e.bootstrap(alternative,names,e.CONFIGS[0],reps=36)
    assert not e.passing(q)["passes"]
    m={d["quantity"]:d for d in q if d["panel"]=="Five"}
    assert m["pool_systems_margin"]["point"]==0. and m["pool_margin"]["point"]>0.
    y=gen.normal(size=(128,2,16))
    ix=gen.permutation(256)
    mock=gen.normal(size=(256,1,len(names),16))
    mock[:,0,names.index("Zero")]=0.
    mock[ix,0,names.index(s.MAIN)]=y.reshape(256,16)
    def fixture(*args):
        yield from ((i,j,mock,None) for i in range(8)for j in range(3))
    with patch.object(r,"verify",return_value=(dict(),y,ix)),patch.object(r,"pred",fixture):
        a=r.pairs(None,doc,None)
    assert not np.any(a["num"][:,:,:,0,names.index(s.MAIN)])
    print("test",len(names),len(comp),len(trial["errors"]),len(trial["gate"]))


if __name__=="__main__":
    algebra()
    names=s.names(Path(sys.argv[1]))
    print("comparator checks",set(e.COMPARISONS)-set(names),flush=True)
    mimic(names)
    print("verified",flush=True)
