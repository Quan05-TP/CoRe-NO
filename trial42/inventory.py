"""Pair exterior histories with run-level cluster names. No answer decoding."""
from pathlib import Path
import json
import numpy as np
from . import protocol as P,experiment as A

PATH=Path(__file__).with_name("records.json")
COUNT=A.RECORDS


def keyset():
    for tag,(p,n) in enumerate(zip(P.TASKS,P.SIZES)):
        for j in range(n):yield f"Real{tag}_{j:03}",p


def group(panel,meta):
    tag=meta["facts"]["id"].removesuffix(".h5")
    return tag.rsplit("_",1)[0] if panel=="fsi"else tag


def checks(folder):
    schedule=PATH.with_name("schedule.json")
    assert P.blob(schedule)==A.SCHEDULE
    pins={"records.json":P.blob(PATH),"schedule.json":A.SCHEDULE}
    records=json.loads(PATH.read_bytes())
    assert len(records)==len(list(keyset()))==102
    names=[]
    for (key,panel),r in zip(keyset(),records):
        index=folder/"index"/(key+".json")
        assert (r["task"],r["key"],r["digest"])==(panel,key,P.blob(index))
        doc=json.loads(index.read_bytes())
        assert doc["key"]==key and len(doc["ids"])==doc["n"]==180
        for part in ("observed","sealed"):
            assert P.blob(folder/part/(key+".npz"))==doc[part]==r[part]
        g=group(panel,doc)
        for idx in doc["ids"]:names.append((panel,idx,g))
    assert len(names)==len(set(z[1]for z in names))==COUNT
    return pins,np.asarray(names)


def order():
    return np.random.default_rng(P.ORDER).permutation(COUNT)


def release(folder,dest):
    from relay35 import guard as G
    pins,names=checks(folder)
    parts=[]
    for k,panel in keyset():
        with np.load(folder/"observed"/(k+".npz"),allow_pickle=False)as z:
            a=z["data"]
        assert a.shape[1]==333
        parts.append(a[:,G.D.FIXED])
    x=np.ascontiguousarray(np.concatenate(parts)[order()])
    assert x.shape==(COUNT,75) and x.dtype==np.float32 and np.isfinite(x).all()
    dest.mkdir(parents=True,exist_ok=True)
    G.save(dest/"readings.npy",x)
    return dict(inventories=pins,order=G.H.digest(names.tolist()),
          locations=G.H.digest(G.addresses().tolist()),file=G.tag(dest/"readings.npy"),
          array=G.digest(x),shape=list(x.shape),mode=G.MODE)
