"""Release the one frozen instrument and commit local reference readers.

This module never opens an outcome array. The audit reads file bytes
only for hash validation. Field scoring lives in a separate module.
"""
import io,json,os,time,zipfile
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from relay35 import extra as E,guard as G,pod
from relay34 import wave_kernel
from continuum25 import acoustic
from . import protocol as A,receipt as R


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=R.encode(value)+b"\n"
    if path.is_file():assert path.read_bytes()==raw
    else:path.write_bytes(raw)


def metadata(args):
    a,b,c,d=args
    assert A.COUNTS==E.COUNTS and A.PANELS==E.PANELS
    assert np.array_equal(R.CORE,G.D.I.CORE)
    names=E.labels(a,d,c)
    for k,n,g in zip(A.PANELS,A.COUNTS,A.GROUPS):
        group=names[names[:,0]==k,2]
        assert len(group)==n and len(set(group))==g
    return names


def release(args,dest,output):
    a,b,c,d=args
    step=E.release(a,d,c,dest)
    meta=metadata(args)
    assert step["order"]==G.H.digest(meta.tolist())
    assert np.array_equal(np.sort(E.order()),np.arange(A.RECORDS))
    raw=(dest/"readings.npy").read_bytes()
    assert R.sha(raw)==step["file"]
    path=output/("Histories36"+step["file"][:10]+".zip")
    R.save(path,{"readings.npy":raw})
    step.update(packet=path.name,sha=R.checksum(path),protocol=R.pin(A.manifest()))
    write(dest/"release.json",step)
    return step


def reference(k,x,pod_path):
    if k=="Hold":return np.zeros((len(x),16))
    if k in ("Trace","TraceJ0"):
        return acoustic.predict(x.copy(),G.MODE,k=="TraceJ0")
    if k in ("GappyPOD","LSE","Localized"):
        return pod.apply(pod.load(pod_path,k),x)[:,R.CORE]
    assert k in ("Circular","Spherical","Directed","Drift")
    return wave_kernel.read(x,wave_kernel.fit(k))[:,:16]


def local(args,dest):
    note=R.read(dest/"release.json")
    assert R.checksum(dest/"readings.npy")==note["file"]
    assert note["protocol"]==R.pin(A.manifest())
    x=np.load(dest/"readings.npy",allow_pickle=False)
    assert G.digest(x)==note["array"]
    folder=dest/"cpu"
    folder.mkdir(parents=True,exist_ok=True)
    pod_path=args[0]/"pod"
    meta={}
    with threadpool_limits(1):
        for k in A.LOCAL:
            file=folder/(k+".npy")
            path=folder/(k+".json")
            if not path.exists():
                t=time.perf_counter()
                p=np.ascontiguousarray(reference(k,x,pod_path),dtype=np.float64)
                elapsed=time.perf_counter()-t
                assert p.shape==(len(x),16) and np.isfinite(p).all()
                G.save(file,p)
                net=R.checksum(pod_path/(k+".npz"))if k in ("GappyPOD","LSE","Localized")else None
                write(path,dict(model=k,seconds=elapsed,readings=note["file"],
                        digest=R.checksum(file),pretrained=net))
            a=R.read(path)
            assert a["readings"]==note["file"] and a["model"]==k and a["digest"]==R.checksum(file)
            meta[k]=a
            print(k,round(a["seconds"],2),a["digest"][:12],flush=True)
    assert G.digest(x)==note["array"]
    write(dest/"static.json",meta)
    return R.pin(meta)


def approve(dest,archive,sha,expected,code,folder):
    # Pin both sides as a single prediction commitment before disclosure.
    raw=R.unpack(archive,sha,["gpu.json"])["gpu.json"]
    doc=json.loads(raw)
    assert R.verify(doc)==expected
    cpu=R.read(dest/"static.json")
    release=R.read(dest/"release.json")
    assert set(cpu)==set(A.LOCAL)and release["protocol"]==R.pin(A.manifest())
    assert doc["common"]["code"]==code
    assert doc["common"]["readings"]==release["file"]
    for k,a in cpu.items():
        assert R.checksum(dest/"cpu"/(k+".npy"))==a["digest"]and a["readings"]==release["file"]
    all_predictions=dict(gpu=doc,cpu=cpu,release=release)
    pin=R.pin(all_predictions)
    folder.mkdir(parents=True,exist_ok=True)
    write(folder/"all_predictions36.json",all_predictions)
    write(folder/"archive.json",dict(pin=pin,gpu=expected,reference=R.pin(cpu),
            code=code,archive=sha,records=A.RECORDS,forecasts=len(A.METHODS)))
    return pin
