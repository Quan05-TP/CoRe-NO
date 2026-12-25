"""Packet assembly after a verified combined prediction commitment.

No target files are decoded by build(). The separate targets() entry
requires both the published document and its external digest.
"""
import json,io
from pathlib import Path
import numpy as np
from . import evaluate as Q,protocol as A,receipt as R,layout as L

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=("frontier36/__init__.py","frontier36/protocol.py","frontier36/receipt.py",
         "frontier36/evaluate.py","frontier36/layout.py","frontier36/measure.py",
         "resolve31/__init__.py","resolve31/propagation.py")


def build(dest):
    files={k:(ROOT/k).read_bytes()for k in SCRIPTS}
    for k,v in files.items():compile(v,k,'exec')
    pins="".join(R.sha(files[k])+"  "+k+"\n"for k in sorted(files)).encode()
    code=R.sha(pins)
    files["pins.sha256"]=pins
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/("Readout36"+code[:10]+".zip")
    R.save(path,files)
    print(path.name,code,R.checksum(path),len(files),path.stat().st_size)
    return code


def read_one(folder,panel,meta):
    wave=panel in A.PANELS[:2]
    if wave:
        key=str(meta["global_id"]-7008)
        path=folder/"sealed"/panel/"reference"/(key+".npz")
        digest=meta["response"]
    else:
        key=meta["key"]
        path=folder/"sealed"/(key+".npz")
        digest=meta["sealed"]
    raw=path.read_bytes()
    assert R.sha(raw)==digest
    with np.load(io.BytesIO(raw),allow_pickle=False)as z:
        if wave:
            a=z["delta"]
            assert z.files==["delta"] and a.shape==(6,10,10)
            v=a[-4:,3:7,:].reshape(1,160)
        else:
            v=z["data"]
            assert z.files==["data"] and v.shape==(meta["n"],160)
    assert np.isfinite(v).all() and v.dtype==np.float32
    return v


def collect(args,labels):
    from relay35 import extra as E,guard as G
    a,b,c,d=args
    windows=[]
    index=[]
    for k in A.PANELS:
        if k in G.H.PRESSURE:path=d
        elif k in G.H.PANELS:path=d/"records"
        elif k=="CBL":path=c/"held"
        elif k in ("Room","Mesh"):path=c/"rooms"
        else:
            assert k=="Nek"
            path=a/"nek"/"nek"
        groups=E.items(a)if k=="Nek"else G.index(d,c,k)
        for ids,g,meta in groups:
            vals=read_one(path,k,meta)
            assert len(ids)==len(g)==len(vals)
            windows.append(vals)
            index.extend((k,s,t)for s,t in zip(ids,g))
    assert np.array_equal(labels,index)
    y=np.concatenate(windows)
    assert y.shape==(A.RECORDS,160)
    return y


def targets(args,dest,commit,expected,out):
    from . import curation as C
    doc=R.read(commit/"all_predictions36.json")
    audit=R.read(commit/"archive.json")
    assert audit["pin"]==expected
    assert Q.check(doc,expected)==audit["gpu"]
    assert R.pin(doc["cpu"])==audit["reference"]
    assert doc["release"]==R.read(dest/"release.json")
    assert R.checksum(dest/"readings.npy")==Q.MASK
    a,b,c,d=args
    assert C.E.check(a,d,c)==doc["release"]["inventories"]
    labels=C.metadata(args)
    order=C.E.order()
    assert np.array_equal(labels,np.load(dest/"labels.npy",allow_pickle=False))
    L.Layout(labels,order).test(labels)
    data={"labels.npy":Q.dump(labels),"order.npy":Q.dump(order),"commit.json":R.encode(doc)}
    for k,v in doc["cpu"].items():
        x=(dest/"cpu"/(k+".npy")).read_bytes()
        assert R.sha(x)==v["digest"]
        data[k+".npy"]=x
    y=collect(args,labels)
    data["truth.npy"]=Q.dump(y)
    assert set(data)==set(Q.INPUT)
    path=out/("Targets36"+expected[:10]+".zip")
    R.save(path,data)
    digest=R.checksum(path)
    _,y2,_,_,h=Q.unpack(path,digest,expected)
    assert np.array_equal(y,y2)
    print(path.name,digest,h,path.stat().st_size,flush=True)
    return path,digest
