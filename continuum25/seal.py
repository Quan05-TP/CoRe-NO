"""Commit to every prediction before scoring. NumPy only."""
from pathlib import Path
import json,sys,os,zipfile
import numpy as np
from . import roster as R
H,I,E=R.H,R.I,R.E
SCHEMA="h25-1"


def census(home,forecast,stop):
    trials=home/("trial_"+H.TRAIN[:10])
    dev=home/"external25"
    history=home/"deployment25"
    c=R.locked(history/"closed.json",R.CLOSED)
    assert c["size"]==E.SIZE
    inputs={m:I.tag(E.inputs(dev,history,m,R.CLOSED))for m in H.MODES}
    aux={m:I.tag(H.join(dev,m,E.EXTRA))for m in I.MODES}
    expected={R.key(*q)+".json" for q in R.tuples()}
    extra=set(R.extras())
    fields={k.replace(".json",".npz")for k in expected}
    extant=lambda d,t:{f.name for f in d.glob(t)}
    assert len(fields)==len(expected)==1408 and len(extra)==54
    assert extant(forecast,"*.json")==expected and extant(forecast,"*.npz")==fields|extra
    assert len(extant(trials,"*.json"))==704 and len(extant(trials,"*.pt"))==1408
    receipts={}
    files={}
    costs={}
    seen={}
    draws={}
    source={}
    identity={}
    for j,q in enumerate(R.tuples()):
        mode,arm,seed,b=q
        name=R.key(*q)
        file=forecast/(name+".npz")
        log=forecast/(name+".json")
        train=trials/(f"{mode}_{seed}_{arm}.json")
        tq=json.loads(train.read_bytes())
        d=json.loads(log.read_bytes())
        assert tq["code"]==H.TRAIN
        assert tuple(tq[k]for k in ("mode","arm","seed"))==q[:3]
        assert tq["slot"] in range(8)and tq["index"]in range(88)
        assert draws.setdefault(seed,tq["clock"]["draw"])==tq["clock"]["draw"]
        assert source.setdefault(mode,tq["source"])==tq["source"]
        assert seen.setdefault(mode,d["cal"])==d["cal"]
        assert len(d["cal"])==64
        target=dict(slot=tq["slot"],index=tq["index"],code=R.CODE,
                    input=inputs[mode],weights=tq["weights"][b],train=H.checksum(train),
                    mode=mode,arm=arm,budget=b,seed=seed)
        assert all(d[k]==v for k,v in target.items())
        for k in ("load","cal_pass","cal_fit","predict","adjustment"):
            assert np.isfinite(d[k])and d[k]>0.
        assert d["data"]==H.checksum(file)
        assert H.checksum(train.with_suffix("."+b+".pt"))==d["weights"]
        with np.load(file,allow_pickle=False)as z:
            want=dict(strip=(H.FULL,160),factor=(R.COUNT,),deep=(R.COUNT,16))
            if arm==H.BUS:
                want.update(logits=(R.COUNT,9),features=(R.COUNT,13),action=(R.COUNT,16))
                assert np.array_equal(z["features"][:,0],z["factor"])
                assert ((z["features"][:,2:]>=0)&(z["features"][:,2:]<=1)).all()
            assert set(z.files)==set(want)
            for k,shape in want.items():
                a=z[k]
                assert a.shape==shape and np.isfinite(a).all()
                assert a.dtype==np.dtype("f8"if k in ("factor","features")else"f4")
            assert (z["factor"]>=0).all()and(z["factor"]<=1.5).all()
            assert np.array_equal(z["strip"][:,I.CORE],z["deep"][:H.FULL])
        files[file.name]=d["data"]
        receipts[log.name]=H.checksum(log)
        identity[train.name]=d["train"]
        if (j+1)%176==0:
            print("recorded",j+1,flush=True)
    for m in I.MODES:
        for a in R.AUX:
            f=forecast/f"replay_{m}_844031_{a}.npz"
            with np.load(f,allow_pickle=False)as z:
                assert str(z["input"])==aux[m]and str(z["mode"])==m and str(z["arm"])==a
                assert str(z["code"])==R.CODE and z["output"].shape==(H.FULL,16)
                assert np.isfinite(z["output"]).all()
                assert len(str(z["weights"]))==len(str(z["receipt"]))==64
            files[f.name]=H.checksum(f)
    for m in H.MODES:
        for a in R.NUMERIC:
            f=forecast/(m+"_"+a+".npz")
            with np.load(f,allow_pickle=False)as z:
                assert str(z["input"])==inputs[m]and str(z["mode"])==m and str(z["arm"])==a
                assert str(z["code"])==R.CODE and z["output"].shape==(R.COUNT,16)
                assert np.isfinite(z["output"]).all()
                assert json.loads(str(z["source"]))==dict(source[m],cal=seen[m])
                costs[f.name]={k:float(z[k])for k in ("setup","training","seconds")}
                assert min(costs[f.name].values())>0
            files[f.name]=H.checksum(f)
        for s in R.SEEDS:
            for b in R.BUDGETS:
                nm=R.key(m,H.BUS,s,b)
                f=forecast/("frozen_"+nm+".npz")
                with np.load(f,allow_pickle=False)as z:
                    assert str(z["record"])==receipts[nm+".json"]
                    assert np.isfinite(z["value"]).all()and np.isfinite(float(z["check"]))
                    assert z["value"].shape==(R.SIZE,4,3,16)
                files[f.name]=H.checksum(f)
    assert len(identity)==704 and len(set(draws.values()))==8
    assert set(files)==fields|extra and set(receipts)==expected
    final=dict(schema=SCHEMA,files=files,records=receipts,trained=identity,
               observations=inputs,replay=aux,closed=R.CLOSED,local=R.LOCAL,
               caps=H.TRAIN,deploy=R.CODE,analytical=costs)
    pin=H.receipt(stop,final)
    print("sealed",pin,flush=True)
    return final


def check(pin,doc):
    assert pin and len(pin)==64
    assert (doc["schema"],doc["caps"],doc["deploy"],doc["closed"],doc["local"])==(
        SCHEMA,H.TRAIN,R.CODE,R.CLOSED,R.LOCAL)
    assert set(doc["files"])=={R.key(*q)+".npz"for q in R.tuples()}|set(R.extras())
    assert set(doc["records"])=={R.key(*q)+".json"for q in R.tuples()}
    assert set(doc["trained"])=={f"{m}_{s}_{a}.json"for m,a,s,b in R.tuples()}
    assert len(doc["files"])==1462
    return doc


def pack(home,path):
    folder=home/("forecast_"+R.CODE[:10])
    lock=home/"all_predictions25.json"
    d=census(home,folder,lock)
    check(H.checksum(lock),d)
    with zipfile.ZipFile(path,"x",8)as z:
        z.write(lock,lock.name)
        for k in sorted(d["records"]):
            assert H.checksum(folder/k)==d["records"][k]
            z.write(folder/k,"records/"+k)
        for j in range(8):
            f=home/f"predict{j}.log"
            z.write(f,"log/"+f.name)
    print("joined",len(d["trained"]),len(d["files"]),path.stat().st_size,flush=True)
    return lock


def audit(archive,sha,train,output):
    import csv,hashlib
    from .measure import table
    assert H.checksum(archive)==sha
    costs=[]
    with zipfile.ZipFile(archive)as z:
        assert not z.testzip()and len(set(z.namelist()))==len(z.namelist())
        lock="all_predictions25.json"
        raw=z.read(lock)
        pin=hashlib.sha256(raw).hexdigest()
        d=check(pin,json.loads(raw))
        for m in H.MODES:
            assert I.tag(E.inputs(train,train/"deployment25",m,R.CLOSED))==d["observations"][m]
        for m in I.MODES:
            assert I.tag(H.join(train,m,E.EXTRA))==d["replay"][m]
        ref={}
        with (output.parent/"training"/"identity.csv").open()as h:
            for t in csv.DictReader(h):
                ref[t["mode"],t["arm"],int(t["seed"])]=t
        assert len(ref)==704
        for m,a,s,b in R.tuples():
            name=R.key(m,a,s,b)
            content=z.read("records/"+name+".json")
            row=json.loads(content)
            t=ref[m,a,s]
            assert d["trained"][f"{m}_{s}_{a}.json"]==row["train"]==t["sha"]
            assert (int(t["slot"]),int(t["index"]))==(row["slot"],row["index"])
            assert row["weights"]==t["model_"+b]
            assert d["records"][name+".json"]==hashlib.sha256(content).hexdigest()
            assert d["files"][name+".npz"]==row["data"]
            costs.append({k:row[k]for k in ("arm","mode","seed","budget","slot",
                        "load","cal_pass","cal_fit","predict","adjustment","data","cal")})
    output.mkdir(exist_ok=True,parents=True)
    table(output/"times.csv",costs)
    with (output/lock).open("wb")as f:
        f.write(raw)
    assert H.checksum(output/lock)==pin
    (output/"archive.sha256").write_text(sha+"  "+archive.name+"\n",encoding="utf8")
    print(pin,len(costs),len(d["files"]))


if __name__=="__main__":
    if sys.argv[1]=="audit":
        audit(Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]))
    else:
        pack(Path(sys.argv[1]),Path(sys.argv[2]))
