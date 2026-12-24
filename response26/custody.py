"""Join H26 responses only after publication of the prediction commitment.

Ship a compact table of prior-reader losses instead of the entire prior
bank. Original predictions are independently checked at both consumption
and verification. Do not transfer the sibling labels to the workstation.
"""
from pathlib import Path
import sys, zipfile, io, json
import numpy as np
from continuum25 import geometry as G
from . import audit as A
P,Q,H,R,I,X=A.P,A.Q,A.H,A.R,A.I,A.X
LOCAL="23297ce628e110248c89232668200e70bdb3b79beccbb04c0ca461d6159ea157"
PREVIOUS=R.locked(P.SRC/"local.json",LOCAL)
LEGACY=tuple("H24."+k for k in PREVIOUS["controls"])
assert len(set(LEGACY))==len(LEGACY)==43
FILE="targets.npz"
EXTERIOR=R.locked(P.SRC/"inputs"/"public.json",A.PUBLIC)
SIBLINGS=R.locked(P.SRC/"inputs"/"signed.json",A.PAIRED)
ROWS=R.locked(P.SRC/"inputs"/"records.json",EXTERIOR["source"])["rows"]
CONDITIONS=tuple(r["group"] for r in ROWS[X.CUT["Square"]][::8])
assert len(CONDITIONS)==len(set(CONDITIONS))==22
assert len(set(r["initial"] for r in ROWS))==len(ROWS)==Q.PUBLIC


def commitment(home,path,pin):
    doc=R.locked(path,pin)
    A.check(doc,doc["code"],LOCAL)
    assert PREVIOUS["inputs"]==doc["inputs"]==A.inputs(home)
    assert PREVIOUS["exterior"]==A.PUBLIC and PREVIOUS["paired"]==A.PAIRED
    return doc


def truth(root):
    output=[]
    for k,name in enumerate(X.PANEL):
        folder=root/"sealed"/name
        items=ROWS[X.CUT[name]]
        numbers=list(X.OFFSETS if k<2 else range(176))
        assert len(items)==len(numbers)
        for i,r in zip(numbers,items):
            assert r["id"]==i and r["panel"]==name
            if k==2:
                assert r["group"]==CONDITIONS[i//8]
            ref=folder/"reference"/f"{i}.npz"
            raw=R.locked(folder/"proof"/f"{i}.json",r["proof"])
            assert raw["initial"]==r["initial"]
            assert raw["input"]==r["input"]==A.stamp(folder/"cache"/f"{i}.npz")
            assert raw["response"]==r["response"]==A.stamp(ref)
            with np.load(ref,allow_pickle=False)as z:
                assert z.files==["delta"]
                a=z["delta"]
            if k<2:
                assert a.shape==(6,10,10)
                a=a[-4:,3:7,:]
            assert a.shape==(4,4,10) and a.dtype==np.float32 and np.isfinite(a).all()
            v=a.ravel()
            assert np.array_equal(v[I.CORE],a[-1,:,3:7].ravel())
            output.append(v)
    y=np.stack(output)
    assert y.shape==(Q.PUBLIC,160)
    return y


def bundle(root):
    for name,digest in PREVIOUS["files"].items():
        assert A.stamp(root/name)==digest
    assert len(PREVIOUS["files"])==20
    return A.mask(root)


def legacy(root,y):
    masks=bundle(root)
    av=y[:,I.CORE].astype(float)
    errors=np.empty((2,8,Q.PUBLIC,len(LEGACY)),float)
    times=[]
    for k,m in enumerate(P.MODES):
        t=Q.masked(root/"external26",m,A.PUBLIC,Q.PUBLIC)
        for i in range(8):
            path=root/"historical"/"public26"/m/f"round{i}.npz"
            with np.load(path,allow_pickle=False) as v:
                assert int(v["index"])==i and str(v["mode"])==m
                assert tuple(v["names"])==tuple(PREVIOUS["controls"])
                assert str(v["source"])==PREVIOUS["prior"] and str(v["input"])==I.tag(t)
                p=v["prediction"][X.RESTORE]
                times.append(dict(mode=m,ordinal=i,**{t:float(v[t])
                         for t in ("inversions","setup","apply")}))
            assert p.shape==(Q.PUBLIC,len(LEGACY),16)
            errors[k,i]=G.rms(p-av[:,None])
    assert np.isfinite(errors).all()
    return errors,masks,times


def gather(root,out,pin,where):
    # Keep Trace in its originally shuffled representation for provenance.
    doc=commitment(root,out,pin)
    y=truth(root)
    v,mask,times=legacy(root,y)
    test=root/"targets"/pin/FILE
    test.parent.mkdir(exist_ok=True,parents=True)
    payload=dict(pin=pin,y=y,legacy=v,mask=mask,code=doc["code"])
    if not test.is_file():
        H.dump(test,**payload)
    with np.load(test,allow_pickle=False)as a:
        assert set(a.files)==set(payload) and all(np.array_equal(b,a[k])for k,b in payload.items())
    inputs={FILE:test}
    inputs.update({n:root/n for n in PREVIOUS["files"] if n.startswith("trace26/")})
    if not where.is_file():
        with zipfile.ZipFile(where,"x",8,compresslevel=3)as z:
            for k,t in inputs.items():
                z.write(t,k)
    with zipfile.ZipFile(where)as z:
        assert z.namelist()==list(inputs) and z.testzip() is None
        assert all(z.read(k)==p.read_bytes() for k,p in inputs.items())
    G.table(out.parent/"legacy_time.csv",times)
    print("packet",where,A.stamp(where),where.stat().st_size,flush=True)


def paired(home):
    base=home/"curator26"
    f=base/"truth.npy"
    r=SIBLINGS["reference"]
    assert A.stamp(f)==r["file"]
    y=np.load(f,allow_pickle=False)
    assert I.tag(y)==r["array"] and y.dtype==np.float32 and y.shape==(Q.SIGNED,160)
    labels=R.locked(base/"sources.json",SIBLINGS["source"])["rows"]
    exp=[[k,i,d,I.source(k,d,i)] for k in I.FAMILIES for i,d in Q.blocks()]
    assert exp==[v[:4] for v in labels]
    assert len({v[-1] for v in labels})==len(labels)==3*Q.NFILE
    assert np.isfinite(y).all()
    return y


def packet(home,pin,archive,digest):
    d=commitment(home,home/A.RECORD,pin)
    assert digest==A.stamp(archive)
    names=[n for n in PREVIOUS["files"] if n.startswith("trace26/")]
    refs={}
    with zipfile.ZipFile(archive)as z:
        assert z.namelist()==[FILE,*names]
        with np.load(io.BytesIO(z.read(FILE)),allow_pickle=False) as u:
            assert str(u["pin"])==pin and str(u["code"])==d["code"]
            a,v,b=u["y"],u["legacy"],u["mask"]
            assert np.array_equal(A.mask(home),b) and b.dtype==bool
            assert a.shape==(Q.PUBLIC,160) and a.dtype==np.float32
            assert v.shape==(2,8,Q.PUBLIC,len(LEGACY)) and v.min()>=0.
            assert np.isfinite(v).all() and np.isfinite(a).all()
        for name in names:
            raw=z.read(name)
            assert A.A.ident(raw)==PREVIOUS["files"][name]
            with np.load(io.BytesIO(raw),allow_pickle=False) as t:
                m,k=str(t["mode"]),str(t["arm"])
                assert m in P.MODES and k in ("Trace","TraceJ0")
                assert name==f"trace26/{m}_{k}.npz" and str(t["input"])==d["inputs"][m]
                assert t["output"].shape==(Q.TOTAL,16) and np.isfinite(t["output"]).all()
                refs[m,k]=t["output"][A.order()].astype(float)
    return d,a.astype(float),v,b,refs


if __name__=="__main__":
    gather(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
