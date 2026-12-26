"""Anti-leakage path for a single sealed run. No training dependency."""
import json,io,zipfile
from pathlib import Path
import numpy as np
from . import protocol as A,records as R,seal

CODE="7b23b227eb61c71dffc78bbeb5716700553ff3b96448ff6f5e5062c30f3161c8"
PROTOCOL="c9c1ccef3ceaa890bd160b60967430fc01092b56f2016ec61e9d2b1f70b4b7a9"
NAME="all_predictions44.json"
STATIC=A.STATIC[:3]


def check(d):
    g=d["gpu"]
    r=d["release"]
    c=d["cpu"]
    assert set(d)=={"gpu","release","cpu"}
    assert g["code"]==r["code"]==CODE and R.pin(A.manifest())==r["protocol"]==PROTOCOL
    assert r["rows"]==A.RECORDS and len(r["components"])==2
    assert len(set(r["columns"]))==A.WIDTH and r["columns"][:75]==list(range(75))
    assert r["file"]==g["readings"] and set(c)==set(STATIC)
    assert len({q["component"]for q in r["components"]})==2
    assert [q["component"]for q in r["components"]]==["isobel","porous"]
    assert all(q["windows"]==6144 for q in r["components"])
    for q in r["components"]:
        for field in ("report","sealed","header"):R.digest(q[field])
    for k,b in c.items():
        assert b["readings"]==g["readings"]and b["code"]==CODE and b["method"]=="cpu"
        assert b["name"]==k and b["clock"]=="static" and b["records"]==A.RECORDS
        assert b["times"]["evaluate"]>0 and b["size"]>0
        R.digest(b["file"])
    assert seal.verify(g)==R.pin(g)
    return R.pin(d)


def approve(base,archive,sha,gpu,repo):
    """Publish the receipt that joins CPU and GPU before answer disclosure."""
    doc=json.loads(R.unpack(archive,sha,["gpu.json"])["gpu.json"])
    assert R.pin(doc)==gpu
    work=base/"run"
    rel=R.read(work/"release.json")
    assert R.checksum(work/"readings.npy")==rel["file"]and R.checksum(work/"index.npy")==rel["index"]
    cpu=R.read(work/"cpu.json")
    for k in STATIC:R.recover(R.forecasts(work,-1,k,"static"),k,cpu[k])
    d=dict(gpu=doc,cpu=cpu,release=rel)
    h=check(d)
    proof=dict(pin=h,archive=sha,gpu=gpu,reference=R.pin(cpu),code=CODE,
               cases=A.RECORDS,files=len(doc["files"]),fits=len(doc["fits"]),
               forecasts=len(A.TRAINED)*len(A.CLOCKS)*8+len(A.STATIC))
    repo.mkdir(parents=True,exist_ok=True)
    R.put(repo/NAME,R.encode(d))
    R.put(repo/"archive.json",R.encode(proof))
    return h


def blob(x):
    with io.BytesIO()as f:
        np.save(f,np.ascontiguousarray(x),allow_pickle=False)
        return f.getvalue()


def array(b):return np.load(io.BytesIO(b),allow_pickle=False)


def get_order(rel):
    u=np.random.default_rng(A.SHUFFLE).permutation(A.RECORDS)
    assert R.sha(blob(u.astype("<i4")))==rel["order"]
    assert np.array_equal(np.sort(u),np.arange(len(u)))
    return u


def courier(base,repo,pin,output):
    # Sole reader of the sealed files after the receipt has been posted.
    doc=R.read(repo/NAME)
    assert R.read(repo/"archive.json")["pin"]==check(doc)==pin
    from . import curate as C
    rel=doc["release"]
    u=get_order(rel)
    x,m,proofs,files=C.index(base,rel["columns"])
    assert proofs==rel["components"] and R.sha(blob(m))==rel["index"]
    assert R.sha(blob(x[u]))==rel["file"]
    outcomes=[]
    for h,p in zip(proofs,files):
        raw=p.read_bytes()
        assert R.sha(raw)==h["sealed"]
        a=array(raw)
        assert a.shape==(h["windows"],16)and a.dtype==np.float32 and np.isfinite(a).all()
        outcomes.append(a)
    y=np.concatenate(outcomes)
    assert y.shape==(A.RECORDS,16)
    data={NAME:R.encode(doc),"index.npy":blob(m),"target.npy":blob(y)}
    for k in STATIC:
        stem=R.forecasts(base/"run",-1,k,"static")
        b=stem.with_suffix(".npz").read_bytes()
        assert R.sha(b)==doc["cpu"][k]["file"]
        data[k+".npz"]=b
    file=output/("Targets44"+pin[:10]+".zip")
    R.save(file,data)
    return file.name,R.checksum(file),R.sha(data["target.npy"]),file.stat().st_size


def unpack(file,sha,pin):
    keys=[NAME,"index.npy","target.npy"]+[k+".npz"for k in STATIC]
    data=R.unpack(file,sha,keys)
    doc=json.loads(data[NAME])
    assert check(doc)==pin
    rel=doc["release"]
    u=get_order(rel)
    assert R.sha(data["index.npy"])==rel["index"]
    m=array(data["index.npy"])
    y=array(data["target.npy"])
    assert y.shape==(A.RECORDS,16)and y.dtype==np.float32 and np.isfinite(y).all()
    assert m.shape==(A.RECORDS,4)and m.dtype==np.int32
    assert np.array_equal(m[:,0],np.repeat(np.arange(len(A.PANELS)),A.SIZES))
    for i,g in enumerate(A.GROUPS):
        assert np.array_equal(np.unique(m[m[:,0]==i,1]),np.arange(g))
    start=0
    for h in rel["components"]:
        end=start+h["windows"]
        assert R.sha(blob(y[start:end]))==h["sealed"]
        assert h["windows"]==6144
        start=end
    assert start==A.RECORDS
    cpu={}
    for k in STATIC:
        raw=data[k+".npz"]
        assert R.sha(raw)==doc["cpu"][k]["file"] and len(raw)==doc["cpu"][k]["size"]
        with np.load(io.BytesIO(raw),allow_pickle=False)as f:
            payload={s:f[s]for s in f}
        R.validate(payload,k,A.RECORDS)
        cpu[k]=payload["pred"][0]
    assert not cpu["Hold"].any()
    return doc,m[u],y[u],cpu,R.sha(data["target.npy"])
