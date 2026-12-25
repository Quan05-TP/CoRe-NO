"""Metadata-only overlap checks. Commit cluster labels before scoring."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json,sys
import numpy as np


def tags(rows):
    return [sha256(np.ascontiguousarray(r).tobytes()).hexdigest()for r in rows]


def unique(ids):
    amounts=Counter(ids)
    return dict(items=len(ids),unique=len(amounts),
                multiplicities=sorted(amounts.values(),reverse=True)[:8])


def compare(current,old):
    return dict(earlier=unique(old),current=unique(current),
                overlap=len(set(current).intersection(old)))


def bench(here,base,prior):
    raw=lambda p:json.loads(p.read_bytes())
    now=raw(here/"sources"/"records.json")
    earlier=raw(here.parent/"escape30"/"sources"/"records.json")
    assert "Mantle1" in earlier
    report={}
    for k in ("Mantle1","Mantle2"):
        a,b=[d[k]["facts"]for d in (now,earlier)]
        init=compare(a["first"],b["first"])
        ids=compare(tags(a["clock"]),tags(b["clock"]))
        def get(root):
            with np.load(root/"records"/"observed"/(k+".npz"),allow_pickle=False)as z:
                return tags(z["data"])
        hist=compare(get(base),get(prior))
        report[k]=dict(temperature=init,clocks=ids,exterior=hist)
    h=[r["facts"]for k,r in sorted(now.items())if k.startswith("Cooling")]
    report["Cooling"]={k:unique([str(t[k])for t in h])for k in ("cooling","first","second")}
    h=[r["facts"]for k,r in sorted(now.items())if k.startswith("Silicon")]
    g=[v["geometry"]for v in h]
    kinds=Counter(v["mode"]for v in h)
    _,index=np.unique(g,return_inverse=True)
    report["Silicon"]=dict(groups=index.ravel().tolist(),geometry=unique(g),mode=dict(kinds))
    h=[v["facts"]for k,v in sorted(now.items())if k in ("Viking","Overthrust","Marmousi")]
    report["media"]={k:[{n:y[n]for n in ("min","max","section","cfl_fraction")}
                    for y in now[k]["facts"]["fields"]]for k in ("Viking","Overthrust","Marmousi")}
    for n in ("model","slice","oid"):
        def samples(doc):
            return [t["facts"][n]for k,t in sorted(doc.items())if k.startswith("Devito")]
        report["Devito"+n]=compare(samples(now),samples(earlier))
    report["mix"]=unique([item for k,v in now.items()if k.startswith("Mix") for item in v["facts"]["first"]])
    values=[]
    for folder in sorted((base/"records"/"observed").glob("*.npz")):
        with np.load(folder,allow_pickle=False)as z:values.extend(tags(z["data"]))
    report["exteriorFull"]=unique(values)
    assets=here/"sources"
    q=assets/"lineage.json"
    data=json.dumps(report,indent=1,sort_keys=True)+"\n"
    if q.exists():assert q.read_bytes()==data.encode()
    else:q.write_bytes(data.encode())
    print(q,sha256(data.encode()).hexdigest())
    return report


if __name__=="__main__":
    report=bench(Path(__file__).resolve().parent,*map(Path,sys.argv[1:]))
    for k,r in report.items():print(k,str(r)[:650])
