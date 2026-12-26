"""Verify panel composition, release exterior reports and fit local references.

Reads SHA-256 digests of sealed outcomes but never decodes them.
The only disclosed data file contains a shuffled array of exterior values.
"""
from collections import Counter
from pathlib import Path
import io,time,json
import numpy as np
from . import protocol as A,records as R

from .custody import CODE,PROTOCOL
PINS={"isobel":"6ffedc86eb61c068ef9aba0cf0c3e759a605dba04af1ec4939a0e9e8add9102b",
      "porous":"9a814d926b4fb40aecabc71bdc45602e0fcb60e498baed032c94031c8f6fd896"}


def metadata(name):
    if name=="isobel":
        taps=((320,(16,32,48)),(860,(8,12,16)))
        fields=[(i,s,b,d,t) for i in range(4) for s in (1,2)
                for b,gaps in taps for d in gaps for t in range(128)]
        # Double the frequency and use the low bit for the half.
        rows=[(0,i,d,2*b+int(t>=64))for i,s,b,d,t in fields]
    else:
        assert name=="porous"
        runs=tuple(range(1,12))+(14,)
        fields=[(i,k,start,w,pos)for i in range(2) for k in runs
                for start in range(4) for w in (20,40,60,80)for pos in range(16)]
        rows=[(i+1,runs.index(k),start,w)for i,k,start,w,pos in fields]
    return np.asarray(fields,"<i4"),np.asarray(rows,"<i4")


def index(base,cols):
    # Sampling scripts C and Z already store only the available 83
    # columns in exactly design43.forward.columns() order.
    from design43 import forward as H
    assert np.array_equal(H.columns(),cols)
    inputs=[]
    proofs=[]
    paths=[]
    meta=[]
    for i,(key,seal)in enumerate(PINS.items()):
        folder=base/key
        header=folder/"manifest.json"
        m=R.read(header)
        assert R.pin(m)==seal and len(m["pieces"])==(352,240)[i]
        for k in ("sealed","groups","report"):
            assert R.checksum(folder/(k+".npy"))==m[k]
        h,rows=metadata(key)
        t=np.load(folder/"groups.npy",allow_pickle=False)
        assert t.dtype==np.int32 and np.array_equal(h,t)
        a=np.load(folder/"report.npy",allow_pickle=False)
        assert a.shape==(6144,A.WIDTH) and a.dtype==np.float32 and np.isfinite(a).all()
        inputs.append(a)
        meta.append(rows)
        proofs.append(dict(component=key,header=R.checksum(header),report=m["report"],
                           sealed=m["sealed"],windows=len(t),manifest=seal,groups=m["groups"]))
        paths.append(folder/"sealed.npy")
    x,m=np.concatenate(inputs),np.concatenate(meta)
    assert np.array_equal(m[:,0],np.repeat(np.arange(3),A.SIZES))
    assert np.array_equal(m[6144:9216,1:],m[9216:,1:])
    assert [len(np.unique(m[m[:,0]==j,1]))for j in range(3)]==list(A.GROUPS)
    return x,m,proofs,paths


def array(a):
    with io.BytesIO()as b:
        np.save(b,np.ascontiguousarray(a),allow_pickle=False)
        return b.getvalue()


def order():
    return np.random.default_rng(A.SHUFFLE).permutation(A.RECORDS)


def release(base,output):
    from . import forward as F
    assert R.pin(A.manifest())==PROTOCOL
    cols=F.columns()
    assert np.array_equal(cols[:75],np.arange(75))
    assert len(set(cols))==A.WIDTH and cols.min()==0 and cols.max()<355
    a,m,proofs,_=index(base,cols)
    assert a.shape==(A.RECORDS,A.WIDTH)
    u=order()
    assert np.array_equal(np.sort(u),np.arange(len(a)))
    dest=base/"run"
    dest.mkdir(exist_ok=True)
    raw=array(a[u])
    file=R.sha(raw)
    R.put(dest/"readings.npy",raw)
    R.put(dest/"index.npy",array(m))
    path=output/("Histories44"+file[:10]+".zip")
    R.save(path,{"readings.npy":raw})
    d=dict(protocol=PROTOCOL,code=CODE,file=file,packet=path.name,sha=R.checksum(path),
           order=R.sha(array(u.astype("<i4"))),columns=cols.tolist(),components=proofs,
           index=R.checksum(dest/"index.npy"),rows=len(u),size=path.stat().st_size)
    R.put(dest/"release.json",R.encode(d))
    return d


def baseline(task):
    from design43 import reference as V
    dest,key=task
    assert key in A.STATIC[:3]
    proof=R.read(dest/"release.json")
    assert proof["file"]==R.checksum(dest/"readings.npy")
    x=np.load(dest/"readings.npy",allow_pickle=False)
    assert x.shape==(A.RECORDS,A.WIDTH)
    stem=R.forecasts(dest,-1,key,"static")
    if not stem.with_suffix(".json").exists():
        start=time.perf_counter()
        a=np.ascontiguousarray(x[:,V.ordering()])
        if key=="Hold":v=np.zeros((len(x),16),dtype="f4")
        else:
            parts=[]
            for j in range(0,len(a),2880):
                parts.append(V.physical(a[j:j+2880],key=="TraceJ0"))
                print(key,j+len(parts[-1]),round(time.perf_counter()-start,2),flush=True)
            v=np.concatenate(parts)
        meta=dict(clock="static",code=CODE,readings=proof["file"],method="cpu",
                  times=dict(evaluate=time.perf_counter()-start))
        R.store(stem,key,meta,dict(pred=v[None]))
    data,q=R.recover(stem,key)
    assert q["code"]==CODE and q["readings"]==proof["file"]
    if key=="Hold":assert not data["pred"].any()
    return q


def local(base):
    from concurrent.futures import ProcessPoolExecutor
    dest=base/"run"
    with ProcessPoolExecutor(2)as pool:
        r=list(pool.map(baseline,[(dest,k)for k in ("Trace","TraceJ0","Hold")]))
    d={a["name"]:a for a in r}
    assert set(d)==set(A.STATIC[:3])
    R.put(dest/"cpu.json",R.encode(d))
    print("CPU references",R.pin(d),flush=True)
    return d


if __name__=="__main__":
    import sys
    local(Path(sys.argv[1]))
