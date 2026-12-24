"""Commit new predictions. Do not load any field targets in this module."""
from pathlib import Path
import json
import sys
import zipfile
import numpy as np
from response26 import audit as E
from continuum25 import geometry as G
from . import plan as A
P,R,H,I = A.P,A.R,A.H,A.I
VERSION = "H27_1"


def load(f,arm):
    with np.load(f,allow_pickle=False) as z:
        fields = {k:z[k] for k in z.files}
    for v in fields.values():
        assert v.shape[0] == A.N
    for j in range(0,A.N,A.Q.PUBLIC):
        part = {k:v[j:j+A.Q.PUBLIC] for k,v in fields.items()}
        E.verify(part,arm,len(part["strip"]))
    for k,v in fields.items():
        assert v.dtype == np.dtype("f8" if k in ("update","factor","features") else "f4")
    return fields


def check(doc):
    A.check()
    assert doc["version"] == VERSION and doc["upstream"] == A.WEIGHTS
    assert set(doc)==set(("version","code","upstream","public","local","input","cal",
                         "files","records","training","analytic","max_error"))
    assert 0 <= doc["max_error"] < 3.e-4
    assert all(len(doc[k])==64 for k in ("code","public","local","input","cal"))
    files,logs,numeric = A.names()
    fits = {f"{m}_{s}_{a}.json" for _,_,_,(m,a,s),b in A.inventory()}
    for k,values in (("files",files),("records",logs),("training",fits)):
        assert set(doc[k])==values and all(len(v)==64 for v in doc[k].values())
    assert set(doc["analytic"]) == numeric
    assert all(set(item)=={"setup","training","seconds"} and min(item.values())>0
               and np.isfinite(list(item.values())).all() for item in doc["analytic"].values())
    return doc


def seal(home,code,public,local):
    A.check()
    root = A.outputs(home,code)
    files,logs,numeric = A.names()
    assert files == {f.name for f in root.glob("*.npz")}
    assert logs == {f.name for f in root.glob("*.json")}
    x = I.tag(A.matrix(home,public))
    calibration,training,prediction,records,costs = {},{},{},{},{}
    errors = []
    inputs = {A.MODE:x}
    source = None
    for j,(worker,slot,i,item,budget) in enumerate(A.inventory()):
        m,a,s = item
        tag = R.key(*item,budget)
        f = root/(tag+".npz")
        p = root/(tag+".json")
        model = P.record(home,A.WEIGHTS,item)
        q = json.loads(model.read_bytes())
        if budget==P.CLOCKS[0]:
            E.inspect(q,slot,i,item,A.WEIGHTS)
            training[model.name] = H.checksum(model)
            if source is None:
                source = q["source"]
            assert source==q["source"]
        d = json.loads(p.read_bytes())
        assert training[model.name] == H.checksum(model)
        E.validate(d,item,budget,q,training[model.name],calibration,inputs,code)
        assert d["worker"] == worker and d["data"] == H.checksum(f)
        fields = load(f,a)
        if a==P.NOMINEE:
            errors.append(E.check_law(fields))
        prediction[f.name] = d["data"]
        records[p.name] = H.checksum(p)
        if j%160==159:
            print("checked",j+1,flush=True)
    for arm in R.NUMERIC:
        f = root/(A.MODE+"_"+arm+".npz")
        with np.load(f,allow_pickle=False) as z:
            assert str(z["mode"])==A.MODE and str(z["arm"])==arm
            assert str(z["code"])==code and str(z["input"])==x
            assert z["output"].shape==(A.N,16) and np.isfinite(z["output"]).all()
            assert json.loads(str(z["source"]))==dict(source,cal=calibration[A.MODE])
            costs[f.name] = {k:float(z[k]) for k in ("setup","training","seconds")}
        prediction[f.name] = H.checksum(f)
    assert len(errors)==16
    return check(dict(version=VERSION,code=code,upstream=A.WEIGHTS,public=public,local=local,
                      input=x,cal=calibration[A.MODE],training=training,files=prediction,
                      records=records,analytic=costs,max_error=max(errors)))


def pack(home,code,public,local,path):
    doc = seal(home,code,public,local)
    pin = H.receipt(home/A.RECORD,doc)
    root = A.outputs(home,code)
    if not path.exists():
        with zipfile.ZipFile(path,"x",8) as z:
            z.write(home/A.RECORD,A.RECORD)
            for k,h in sorted(doc["records"].items()):
                assert H.checksum(root/k)==h
                z.write(root/k,k)
    print("commitment",pin,len(doc["files"]),path.stat().st_size,flush=True)
    return pin,H.checksum(path)


def audit(path,digest,manifest,code,local,output,parent):
    # Require complete equality to the *published* H26 model commitments.
    assert H.checksum(path)==digest
    prior = json.loads((parent/E.RECORD).read_bytes())
    E.check(prior,A.WEIGHTS,prior["local"])
    local_doc = R.locked(manifest/"local.json",local)
    priordata = G_csv(parent/"times.csv")
    cals = {q["cal"] for q in priordata if q["mode"]==A.MODE}
    identities = {}
    for folder in (parent, R.SRC/"results"/"training"):
        for q in G_csv(folder/"identity.csv"):
            if q["mode"]==A.MODE:
                name = q["mode"]+"_"+q["seed"]+"_"+q["arm"]+".json"
                assert name not in identities
                identities[name] = q
    assert len(cals)==1 and len(identities)==480
    times = []
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        raw = z.read(A.RECORD)
        doc = check(json.loads(raw))
        assert sorted(z.namelist())==sorted([A.RECORD,*doc["records"]])
        assert doc["code"]==code and doc["local"]==local and doc["cal"] in cals
        assert doc["public"]==local_doc["public"] and doc["input"]==local_doc["input"]
        assert doc["training"]=={k:v for k,v in prior["training"].items() if k in identities}
        assert len(doc["training"])==480
        for worker,j,i,item,b in A.inventory():
            m,a,s = item
            name = f"{m}_{s}_{a}.json"
            q = identities[name]
            assert q["sha"]==doc["training"][name] and int(q["slot"])==j and int(q["index"])==i
            tag = R.key(*item,b)
            data = z.read(tag+".json")
            d = json.loads(data)
            assert d["worker"]==worker and E.A.ident(data)==doc["records"][tag+".json"]
            assert d["data"]==doc["files"][tag+".npz"]
            meta = dict(slot=j,index=i,weights={k:q["model_"+k] for k in P.CLOCKS})
            E.validate(d,item,b,meta,q["sha"],{m:doc["cal"]},{m:doc["input"]},code)
            times.append({k:d[k] for k in ("arm","mode","seed","budget","slot","worker",
                                            *E.TIMES,"data","cal")})
    assert len(times)==A.SIZE
    pin = H.receipt(output/A.RECORD,doc)
    assert pin==E.A.ident(raw)
    G.table(output/"times.csv",times)
    H.receipt(output/"archive.json",dict(file=path.name,digest=digest,pin=pin))
    print("committed",pin,len(doc["files"]),flush=True)


def G_csv(path):
    import csv
    with path.open(encoding="utf8",newline="") as h:
        return list(csv.DictReader(h))


if __name__=="__main__":
    archive,sha,dest,code,local = sys.argv[1:]
    folder = Path(dest)
    audit(Path(archive),sha,folder/"sources",code,local,
          folder/"commitment",P.SRC/"results"/"commitment")
