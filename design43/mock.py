"""A field-free test over the full schema. Does not accept real labels."""
import time
from pathlib import Path
import numpy as np
from . import protocol as A,records as R,scoring as S


def labels():
    # Unequal numbers of runs for some settings. Recover weighted sums,
    # including a constant-zero stratum and a singleton.
    rows=[]
    for i,(n,g)in enumerate(zip(A.SIZES,A.GROUPS)):
        k=np.arange(n)
        c=k%g
        if i==3:c[:300]=0
        t,z=np.ones(n,int),np.full(n,20)
        if i<10:
            t=2**(k%3)
            z=20*(1+k//3%3)if i!=4 else z
        rows.append(np.column_stack([np.full(n,i),c,t,z]))
    return np.concatenate(rows).astype("i4")


def case(m,i,key,clock):
    rng=np.random.default_rng(1091+87*(i+1)+1199*A.CLOCKS.index(clock)if i>=0 else 950)
    n=len(m)
    x=rng.normal(size=(n,16)).astype("f4")
    base=np.random.default_rng(845).normal(size=(n,16)).astype("f4")
    if key=="Hold":return {"pred":np.zeros_like(x)[None]}
    p=S.POS[key+"."+A.columns(key)[0]]if i>=0 else S.POS[key]
    if key not in A.JOINT:return {"pred":(.36*base+(.19+.002*p)*x)[None]}
    idx=np.arange(n)
    v=rng.normal(size=(n,6)).astype("f4")
    win=(v[:,0]>0)*2+(v[:,5]<0)
    j=rng.integers(0,4,size=(10,n),dtype=np.uint8)
    j[0]=win
    j[1]=v[:,1:5].argmin(1)
    j[2]=win//2*2+(idx%2)
    j[3]%=3
    j[6:]=np.arange(4)[:,None]
    paths=np.stack([.35*base+(.19+.002*p+.01*l)*x for l in range(4)])
    pred=paths[j,idx]
    if key not in A.FEATURED:pred,j=pred[:1],j[:1]
    return dict(pred=pred,layout=j,value=v,confidence=rng.normal(size=(*j.shape,2)).astype("f4"))


def exercise(dest=None):
    started=time.monotonic()
    m=labels()
    y=np.random.default_rng(845).normal(size=(len(m),16)).astype("f4")
    y[(m[:,0]==3)&(m[:,1]==1)]=0.
    y[(m[:,0]==2)&(m[:,2]==1)]=0.
    tables=S.Tables(m,y)
    for k in A.STATIC:tables.fixed(k,case(m,-1,k,"static")["pred"][0])
    checks=[]
    for count,(i,k,c) in enumerate(S.sequence(),1):
        if i<0:continue
        d=case(m,i,k,c)
        R.validate(d,k,len(m))
        tables.fitted(i,k,c,d)
        if k in (A.PRIMARY,"DensePolicy") and i==1 and c=="time":
            checks.append(d)
        if count%80==0:print("exercise",count,round(time.monotonic()-started,3),flush=True)
    blocks=tables.finish()
    j=checks[0]["layout"][0].astype(int)
    pair=checks[1]["pred"][6+j,np.arange(len(j))]
    e=np.linalg.norm(pair.astype(float)-y,axis=1)*.25
    i=S.POS["DensePolicy.Replay"]
    assert np.allclose(blocks["cluster"][1,1,i].sum(),e.sum(),rtol=1.e-13)
    # Compare raw windows with a second aggregation for a panel with unequal groups.
    for h in range(6):
        np.testing.assert_allclose(blocks["cluster"][1,1,i,tables.index.starts[3]+h],
            e[(m[:,0]==3)&(m[:,1]==h)].sum(),rtol=1.e-13)
    assert len(tables.done)==1767
    assert S.auc(np.array([False,True]),np.array([1.,1.]))==.5
    assert S.auc(np.array([False,True]),np.array([1.,0.]))==0.
    if dest:
        tag=dict(synthetic=True,forecasts=1671,replays=96)
        h,sha=S.export(dest,blocks,tables.index,tag)
        hd,v=S.fetch(dest,sha,tables.index)
        assert R.pin(hd)==h and hd["synthetic"]
        assert all(np.array_equal(v[k],b)for k,b in blocks.items())
    print("synthetic",len(tables.done),round(time.monotonic()-started,2),flush=True)
    return tables
