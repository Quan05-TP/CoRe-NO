"""Check custody by metadata and byte hashes alone. No field is decoded here."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
from . import acoustic as A,velocimetry as V


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def spec():
    for j in range(32,64):yield f"Room{j:03}","Room",j
    for i in range(1,5):
        for z in A.Z:yield f"Air{i}z{z:02}","Air",(i,z)
    for r in V.RA:
        for n,t in enumerate(V.TIMES):
            yield f"Piv{r}t{n:02}","Piv",(r,t)


def ages(key,panel,index,m):
    if panel=="Room":
        assert m["idx"]==1000+index and m["group"]==key
        assert m["source"]==A.A.BASE+f"room_{index:03}.hdf5/content"
        assert len(m["digests"])==14 and len(m["center"])==5
        z=np.asarray(m["center"])[:,None]+np.arange(12,193,12)
        t,ids=A.A.table(key,"Room",z)
        return t.reshape(-1,7),ids
    if panel=="Air":
        assert m["origin"]==A.MESH.format(index[0]) and m["group"]=="Air"
        s=51*48*4000*4
        pos=1144+s*index[1]
        for start,length,sha in m["ranges"]:
            assert start==pos and re.fullmatch("[0-9a-f]{64}",sha)
            pos+=length
        assert pos==1144+s*(index[1]+1)
        times=A.CUTS[None,:,None]+np.array(A.STRIDES)[:,None,None]*np.arange(-4,3)
        ids=[f"{key}_{p}_{dt}_{j}"for p in range(5)for dt in A.STRIDES for j in range(32)]
        return np.tile(times.reshape(-1,7),(5,1)),ids
    assert panel=="Piv" and m["group"]==index[0] and m["source"]==V.URL
    t=index[1]+np.array(V.SPANS)[:,None]*np.arange(-4,3)
    assert t.min()==m["begin"] and t.max()+1==m["end"]
    assert len(m["missing"])==3 and min(m["missing"])>=0
    assert all(a>=0 and 0<n<=V.SIZE-a and re.fullmatch("[0-9a-f]{64}",h)
               for a,n,h in m["ranges"])
    return np.tile(t,(3,1)),[f"{key}_{width}_{dt}"for width in V.WIDTH for dt in V.SPANS]


def audit(base,old,dest):
    docs={}
    names=set()
    runs=set()
    earlier=set()
    missing=np.zeros(3,dtype=int)
    totals={"Room":0,"Air":0,"Piv":0}
    for i in range(32):
        m=json.loads((old/"index"/f"Room{i:03}.json").read_bytes())["facts"]
        earlier.add(m["idx"])
    assert earlier==set(range(1000,1032))
    for key,panel,index in spec():
        r=json.loads((base/"index"/(key+".json")).read_bytes())
        assert r["key"]==key and key not in docs
        m=r["facts"]
        if panel=="Room":runs.add(m["idx"])
        if panel=="Piv":missing+=m["missing"]
        times,ids=ages(key,panel,index,m)
        assert r["times"]==times.tolist() and r["ids"]==ids
        assert len(ids)==r["n"]==len(set(ids)) and not names.intersection(ids)
        names.update(ids)
        for stage in ("observed","sealed"):
            p=base/stage/(key+".npz")
            assert digest(p)==r[stage]
        totals[panel]+=len(ids)
        docs[key]=r
    assert len(runs)==32 and not earlier.intersection(runs)
    assert totals==dict(Room=5120,Air=5760,Piv=513) and len(names)==11393
    data=dict(totals=totals,missing=missing.tolist(),windows=len(names),records=docs)
    blob=(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()
    if dest.is_file():assert dest.read_bytes()==blob
    else:dest.write_bytes(blob)
    print(totals,"missing",missing,"sha",digest(dest))


def check():
    V.check()
    grid=np.arange(51*48,dtype="f4").reshape(51,48,1)
    z=np.arange(4000,dtype="f4")[None,None,:]
    records,t=A.reduce_plane(z+grid)
    assert records.shape==(480,7,20,20)and t.shape==(480,7)
    for j,(a,b)in enumerate(A.ORIGINS):
        section=slice(j*96,j*96+96)
        expected=(b+A.A.J)*48+a+A.A.I
        actual=records[section][:,:,A.A.I,A.A.J]
        np.testing.assert_allclose(actual,t[section][:,:,None]+expected-8,atol=1.e-4,rtol=1.e-6)
    w=z+grid
    w[...,97:]+=1.e3
    changed,t=A.reduce_plane(w)
    np.testing.assert_array_equal(changed[t<=96],records[t<=96])
    assert np.max(np.abs(changed[t>118]-records[t>118]))>900
    print("checked calibrated axes, filter delay and absence of lookahead")


if __name__=="__main__":
    import sys
    check()
    if len(sys.argv)>1:audit(*(Path(k)for k in sys.argv[1:]))
