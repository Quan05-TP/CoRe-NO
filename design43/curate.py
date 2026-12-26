"""Verify panel composition, release exterior reports and fit local references.

Reads SHA-256 digests of sealed outcomes but never decodes them.
The only disclosed data file contains a shuffled array of exterior values.
"""
from collections import Counter
from pathlib import Path
import io,time,json
import numpy as np
from . import protocol as A,records as R

INSTRUMENTS="df283a63cd70cf83831e1de298aee1a294fd05925106f6d91df114abdbfcda1e"
CODE="0b8fc5a49755589c4b8cf53324749dc03b0f4e911fab34702dd548ef38f925cf"
PROTOCOL="0c2d57be23fe8ac5258372d4ffedc33f28d0e5339abcccc0fccca74b24da0153"


def cases(base):
    from . import capture as C
    path=Path(__file__).with_name("instruments.json")
    recorded=R.read(path)
    assert R.sha((json.dumps(recorded,sort_keys=True,indent=1)+"\n").encode())==INSTRUMENTS
    folder=base/"instrument"
    cases=list(C.list_cases())
    assert len(recorded)==len(cases)==156
    for (code,s),marks in zip(cases,recorded):
        assert C.check(folder,code,s)==marks
        if code.startswith("obs"):
            p=int(code[3])
            group=s["track"].removesuffix(".h5").split("_")[0]
        else:
            assert s["panel"]=="air"
            p=4
            group="room"
        yield folder,code,p,group
    for j in range(9):yield base/"buoyancy","RIHAC_%02d"%j,5,str(j)
    for j in range(1,24):yield base/"buoyancy","Heated_%02d"%j,6,str(j)
    for p,key in enumerate(A.PANELS[7:],7):yield base/"simulated",key,p,None


def proof(folder,code,p,group):
    path=folder/"manifest"/(code+".json")
    m=R.read(path)
    for name in ("report","sealed"):
        assert R.checksum(folder/name/(code+".npy"))==m[name]
    n=len(m["labels"])
    t=np.asarray(m["labels"],int)
    h=dict(panel=p,component=code,windows=n,header=R.checksum(path),
           report=m["report"],sealed=m["sealed"])
    if p<=6:
        assert t.shape==(n,5)and n==(180,180,180,180,480,576,180)[p]
        assert set(t[:,1])=={1,2,4}
        assert set(t[:,2])==({20}if p==4 else{20,40,60})
        gs=[group]*n
        knobs=t[:,1:3]
        if p==5:
            tick=np.asarray(m["source"]["header"]["time"][-256:],float)
            d=np.diff(tick)
            assert tick.shape==(256,)and d.min()>0.
            h["spacing"]=[float(d.min()),float(d.max())]
    else:
        assert t.shape==(576,6)and (3*t[:,0]+t[:,1]==p-7).all()and (t[:,2]==0).all()
        gs=t[:,3].tolist()
        knobs=np.zeros((n,2),int)
        if p<10:
            assert sorted(Counter(gs).values())==[18]*32
            knobs[:,0]=np.array([6,15,30])[t[:,5]%3]
            knobs[:,1]=np.array([20,30,60])[t[:,5]//3]
        else:assert len(set(gs))==576
    return h,gs,knobs


def index(base,cols):
    meta=[]
    keys=[{}for _ in A.PANELS]
    proofs=[]
    inp=[]
    paths=[]
    for folder,code,p,group in cases(base):
        h,gs,knobs=proof(folder,code,p,group)
        gids=[keys[p].setdefault(g,len(keys[p]))for g in gs]
        n=len(gids)
        meta.append(np.column_stack([np.full(n,p),gids,knobs]))
        a=np.load(folder/"report"/(code+".npy"),allow_pickle=False)
        assert a.shape==(n,355)and a.dtype==np.float32 and np.isfinite(a).all()
        inp.append(a[:,cols])
        paths.append(folder/"sealed"/(code+".npy"))
        proofs.append(h)
    assert len(paths)==len(set(paths))==194
    m=np.concatenate(meta).astype("<i4")
    assert np.array_equal(m[:,0],np.repeat(np.arange(len(A.SIZES)),A.SIZES))
    assert [len(u)for u in keys]==list(A.GROUPS)
    assert sum(len(u)for u in keys)==sum(A.GROUPS)
    return np.concatenate(inp),m,proofs,paths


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
    path=output/("Histories43"+file[:10]+".zip")
    R.save(path,{"readings.npy":raw})
    d=dict(protocol=PROTOCOL,code=CODE,file=file,packet=path.name,sha=R.checksum(path),
           order=R.sha(array(u.astype("<i4"))),columns=cols.tolist(),components=proofs,
           index=R.checksum(dest/"index.npy"),rows=len(u),size=path.stat().st_size)
    R.put(dest/"release.json",R.encode(d))
    return d


def baseline(task):
    from . import reference as V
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
