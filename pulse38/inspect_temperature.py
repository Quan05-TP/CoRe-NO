"""Audit counts and full custody before granting access to any reading."""
import hashlib,json
from pathlib import Path
import numpy as np
from . import temperature as T,inventory,velocimetry


def keyset():
    for key,panel,j in inventory.spec():
        yield key,panel
    for ra in T.B.RA:
        for seed in T.B.SEEDS:
            yield T.label(ra,seed),"Benard"+str(ra)
    yield "Mantle","Mantle"


def audit(tree,folder,dest):
    docs={}
    for rel,sha,ra,seed in T.sources(tree):
        key=T.label(ra,seed)
        doc=json.loads((folder/"index"/(key+".json")).read_bytes())
        assert doc["facts"]==dict(source=T.B.SOURCE,group=seed,ra=ra,dt=T.DT,
                                  size=list(T.SIZE),blob=sha,digest=doc["facts"]["digest"])
        ids,clock,_,_=zip(*T.layout(ra,seed))
        assert doc["times"]==np.array(clock).tolist() and doc["ids"]==list(ids)
        assert doc["n"]==135 and len(ids)==len(set(ids))==135
        docs[key]=doc
    doc=json.loads((folder/"index/Mantle.json").read_bytes())
    assert doc["facts"]["source"]==T.MANTLE and doc["facts"]["blob"]==T.EXSHA
    ids,clock,*_=zip(*T.mantle_layout())
    assert doc["n"]==45 and doc["ids"]==list(ids)and doc["times"]==np.array(clock).tolist()
    docs["Mantle"]=doc
    assert len(docs)==37
    assert len({v["facts"]["digest"]for v in docs.values()})==37
    assert len({v["observed"]for v in docs.values()})==37
    for k,v in docs.items():
        assert k==v["key"]and T.S.saved(folder,k)
    data=dict(records=docs,windows=sum(v["n"]for v in docs.values()))
    assert data["windows"]==4905
    raw=(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()
    if dest.is_file():assert dest.read_bytes()==raw
    else:dest.write_bytes(raw)
    print("temperature",len(docs),data["windows"],inventory.digest(dest))
    return data


def checks(folder):
    src=Path(__file__).resolve().parent
    pins={k:inventory.digest(src/k)for k in ("records.json","temperature.json")}
    a,b=[json.loads((src/k).read_bytes())for k in pins]
    records=dict(**a["records"],**b["records"])
    assert set(records)=={key for key,p in keyset()}
    names=[]
    for key,panel in keyset():
        doc=records[key]
        assert json.loads((folder/"index"/(key+".json")).read_bytes())==doc
        assert T.S.saved(folder,key)
        g=doc["facts"]["group"]
        for idx in doc["ids"]:
            names.append((panel,idx,str(g)))
    assert len(names)==len(set(z[1]for z in names))==16298
    return pins,np.asarray(names)


def order():
    return np.random.default_rng(38181359).permutation(16298)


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
    assert x.shape==(16298,75) and x.dtype==np.float32 and np.isfinite(x).all()
    dest.mkdir(parents=True,exist_ok=True)
    G.save(dest/"readings.npy",x)
    return dict(inventories=pins,order=G.H.digest(names.tolist()),
          locations=G.H.digest(G.addresses().tolist()),file=G.tag(dest/"readings.npy"),
          array=G.digest(x),shape=list(x.shape),mode=G.MODE)
