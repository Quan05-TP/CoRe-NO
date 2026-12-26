"""Packet assembly after a verified combined prediction commitment.

No target files are decoded by build(). The separate targets() entry
requires both the published document and its external digest.
"""
import json,io
from pathlib import Path
import numpy as np
from . import evaluate as Q,experiment as A,receipt as R,layout as L

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=("trial42/__init__.py","trial42/protocol.py","trial42/experiment.py",
         "trial42/receipt.py","trial42/evaluate.py","trial42/layout.py",
         "span41/__init__.py","span41/protocol.py","span41/measure.py",
         "resolve31/__init__.py","resolve31/propagation.py")


def build(dest):
    files={k:(ROOT/k).read_bytes()for k in SCRIPTS}
    for k,v in files.items():compile(v,k,'exec')
    pins="".join(R.sha(files[k])+"  "+k+"\n"for k in sorted(files)).encode()
    code=R.sha(pins)
    files["pins.sha256"]=pins
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/("Readout42"+code[:10]+".zip")
    R.save(path,files)
    print(path.name,code,R.checksum(path),len(files),path.stat().st_size)
    return code


def collect(args,labels):
    from . import inventory as E
    folder=args[1]
    windows=[]
    index=[]
    for k,panel in E.keyset():
        meta=R.read(folder/"index"/(k+".json"))
        assert meta["key"]==k
        path=folder/"sealed"/(k+".npz")
        raw=path.read_bytes()
        assert R.sha(raw)==meta["sealed"]
        with np.load(io.BytesIO(raw),allow_pickle=False)as z:
            v=z["data"]
            assert z.files==["data"] and v.shape==(meta["n"],160)
        assert np.isfinite(v).all()and v.dtype==np.float32
        assert len(meta["ids"])==len(v)
        windows.append(v)
        index.extend((panel,j,E.group(panel,meta))for j in meta["ids"])
    assert np.array_equal(labels,index)
    y=np.concatenate(windows)
    assert y.shape==(A.RECORDS,160)
    return y


def targets(args,dest,commit,expected,out):
    from . import curation as C
    doc=R.read(commit/"all_predictions42.json")
    audit=R.read(commit/"archive.json")
    assert audit["pin"]==expected
    assert Q.check(doc,expected)==audit["gpu"]
    assert R.pin(doc["cpu"])==audit["reference"]
    assert doc["release"]==R.read(dest/"release.json")
    assert R.checksum(dest/"readings.npy")==Q.MASK
    assert C.E.checks(args[1])[0]==doc["release"]["inventories"]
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
    path=out/("Targets42"+expected[:10]+".zip")
    R.save(path,data)
    digest=R.checksum(path)
    _,y2,_,_,h=Q.unpack(path,digest,expected)
    assert np.array_equal(y,y2)
    print(path.name,digest,h,path.stat().st_size,flush=True)
    return path,digest
