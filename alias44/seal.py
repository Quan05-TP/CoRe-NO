"""Collect receipts without the answer, forecasts or training arrays in Git."""
from pathlib import Path
import numpy as np
from . import protocol as A,records as R


def verify(d):
    assert R.pin(d["protocol"])==R.pin(A.manifest())
    code,readings,source=[R.digest(d[k])for k in ("code","readings","source")]
    assert d["shared"]["rows"]==A.SOURCES and d["shared"]["bank"]==source
    assert d["shared"]["code"]==A.BEFORE and d["shared"]["created_by"]in range(8)
    assert set(d["fits"])=={f"{k}_{i}" for k in A.MODELS for i in range(8)}
    assert set(d["files"])=={R.identifier(*q)for q in R.inventory()}
    assert len(d["gpu"])==len(d["done"])==8
    assert len({a["gpu"][0]for a in d["gpu"]})==8
    assert len({i["weights"]for i in d["fits"].values()})==len(d["fits"])
    draws=[]
    for i,(gpu,done)in enumerate(zip(d["gpu"],d["done"])):
        assert gpu["gpu"][1].find("A800")>=0 and len(gpu["gpu"][0])==16
        assert gpu["slot"]==i and gpu["source"]==source and gpu["code"]==code
        assert done==dict(slot=i,code=code,readings=readings,source=source,models=list(A.roster(i)))
        keys=set()
        for k in A.MODELS:
            a=d["fits"][f"{k}_{i}"]
            assert a["model"]==k and a["slot"]==i and a["source"]==source and a["code"]==(code if k in A.EXTRA else A.BEFORE)
            assert a["gpu"][0]==gpu["gpu"][0]
            R.digest(a["weights"])
            seq=a["clock"]
            assert seq["seed"]==A.SEEDS[i]and seq["parameters"]>0 and seq["average"]
            assert all(seq[f]==v for f,v in A.BUDGET.items())
            keys.add(R.digest(seq["draw"]))
            q=seq["quantum"]
            v=seq["history"]
            cap=seq["limit"]
            fixed=seq["fixed"]
            assert v[-1][0]>=fixed and v[-1][1]>cap and v[-1][0]<=seq["maximum"]
            assert all(t>0. and r==(j+1)*q and (j==0 or t>v[j-1][1])for j,(r,t)in enumerate(v))
            assert seq["used"]==dict(time=[w for w in v if w[1]<=cap][-1],fixed=v[fixed//q-1])
            assert a["total"]>=a["seconds"]-.1 and a["seconds"]>=v[-1][1]-.1
            assert len(a["checks"])==2 and [w[0]for w in a["checks"]]==list(A.CLOCKS)
            assert all(np.isfinite(q[1:]).all()for q in a["checks"])
        assert len(keys)==1
        draws.append(keys.pop())
    assert len(set(draws))==8
    for i,k,c in R.inventory():
        a=d["files"][R.identifier(i,k,c)]
        assert a["name"]==k and a["clock"]==c and a["records"]==A.RECORDS
        assert a["code"]==code and a["source"]==source and a["readings"]==readings
        assert a["slot"]==(i if i>=0 else A.STATIC.index(k)-3)
        R.digest(a["file"])
        assert a["size"]>0 and min(a["times"].values())>0
        if i>=0:
            assert a["weights"]==d["fits"][f"{k}_{i}"]["weights"]
            assert set(a["times"])==set(A.columns(k))
        else:assert set(a["times"])=={"fit","evaluate"}
    return R.pin(d)


def collect(home,code):
    root=home/("job"+R.digest(code)[:10])
    assert R.checksum(home/("src"+code[:10])/"pins.sha256")==code
    access=R.read(root/"access"/"available.json")
    readings=R.checksum(root/"access"/"readings.npy")
    assert access==dict(code=code,protocol=R.pin(A.manifest()),readings=readings)
    old=home/("job"+A.BEFORE[:10])
    shared=R.read(old/"shared"/"bank.json")
    source=R.checksum(old/"shared"/"bank.npy")
    assert source==shared["bank"]
    gpu=[R.read(root/f"gpu{i}.json")for i in range(8)]
    done=[R.read(root/"out"/str(i)/"complete.json")for i in range(8)]
    fits={}
    for f in sorted((old/"models").glob("*.json"))+sorted((root/"models").glob("*.json")):
        assert f.stem not in fits
        q=R.read(f)
        assert (q["model"] in A.EXTRA)==(f.parent.parent==root)
        assert R.checksum(f.with_suffix(".pt"))==q["weights"]
        fits[f.stem]=q
        if len(fits)%64==0:print("fit",len(fits),flush=True)
    d={}
    for j,(i,k,c)in enumerate(R.inventory()):
        out,rec=R.recover(R.forecasts(root,i,k,c),k)
        if j%80==0:print("forecast",j,k,flush=True)
        d[R.identifier(i,k,c)]=rec
        del out
    assert len(d)==len(list((root/"out").glob("*/*.npz")))
    doc=dict(code=code,source=source,readings=readings,shared=shared,
             gpu=gpu,done=done,files=d,fits=fits,protocol=A.manifest())
    return doc,verify(doc)


def write(home,code,dest):
    doc,h=collect(home,code)
    R.save(dest,{"gpu.json":R.encode(doc)})
    print("sealed",len(doc["fits"]),len(doc["files"]),flush=True)
    return h,R.checksum(dest)
