"""Pre-score integrity checks. No central targets are opened by this module."""
from pathlib import Path
import sys
import json
import numpy as np
from . import protocol as p
from .schedule import (search_schedule, label, seal_search, validate_record,
                       read_shard, SEARCH, RATES)
from .archive import stamp, get, put, sha
from .policy_fit import POLICY_TIME, POLICY_STEPS, POLICY_LR
from .recoverable import TRIALS
from .predict import verified, bundle, RISK, MAIN, KINDS
from .acquire import DETERMINISTIC, decision_files, POLICY
from .legacy import CODE
from .catalogue import expected
from .geometry import ACTIVE, PAIRS

SLOTS=range(len(p.SEEDS))


def protocol_digest():
    return sha((json.dumps(p.manifest(),sort_keys=True,allow_nan=False)+"\n").encode())


def same(items):
    seq=set(items)
    if len(seq)!=1:raise ValueError(("expected a single identity",len(seq)))
    return seq.pop()


def selected(base,more,require_rates=True):
    draws={k:[]for k in p.TUNESEEDS}
    banks=[]
    checks=[]
    weights={}
    search={}
    for root,methods in ((base,SEARCH),(more,TRIALS)):
        rates=seal_search(root,methods,save=False)
        if require_rates:assert get(root/"rates.json")==rates
        weights.update(rates)
        for slot,agenda in enumerate(search_schedule(methods)):
            fdir=root/"search"
            assert get(fdir/f"finished{slot}.json")==dict(count=len(agenda),slot=slot)
            for m,r,lr in agenda:
                key=label(m,r,lr)
                f=fdir/(key+".json")
                a=get(f)
                assert a["slot"]==slot and key not in search
                draws[r].append(a["stats"]["draw"])
                banks.append(a["training"])
                checks.append(a["validation"])
                search[key]=stamp(f)
    assert set(weights)==set(p.NEURAL)
    assert len(search)==len(weights)*len(p.TUNESEEDS)*len(RATES)
    return dict(rates=weights,search=search,training=same(banks),validation=same(checks),
                draws={str(k):same(v)for k,v in draws.items()})


def readers(base,more,tuned,verify_files=True):
    draws={}
    training=[]
    outputs={}
    for slot,r in enumerate(p.SEEDS):
        order=[]
        for m in p.NEURAL:
            root=more if m in TRIALS else base
            f=root/"models"/f"{m}_{slot}.json"
            a=get(f)
            assert a["slot"]==slot
            validate_record(a,m,r,tuned["rates"][m]["lr"],135.,16384)
            if verify_files:assert stamp(f.with_suffix(".pt"))==a["file"]
            assert "A800" in a["stats"]["gpu"]
            order.append(a["stats"]["draw"])
            training.append(a["training"])
            outputs[f.stem]=dict(meta=stamp(f),weights=a["file"])
        draws[str(r)]=same(order)
    assert len(set(draws.values()))==len(p.SEEDS)
    return dict(models=outputs,training=same(training),draws=draws)


def selectors(design,verify_files=True):
    models={}
    banks={}
    draws={}
    for slot,r in enumerate(p.SEEDS):
        order=[]
        for m in p.READERS:
            for tick in p.MILESTONES:
                tag=f"{m}_{tick}"
                root=design/tag
                f=root/f"source{slot}.json"
                a=get(f)
                assert a["slot"]==slot and a["phase"]==5 and a["rows"]==98304
                assert len(a["fixed"])==6 and all(0<=i<45 for i in a["fixed"])
                banks[f"{tag}/{f.stem}"]=stamp(f)
                for k in POLICY:
                    q=root/f"{k}{slot}.json"
                    z=get(q)
                    assert a["train"]==z["bank"]
                    validate_record(z,k,r+30000,POLICY_LR,POLICY_TIME,POLICY_STEPS)
                    if verify_files:assert stamp(q.with_suffix(".pt"))==z["file"]
                    order.append(z["stats"]["draw"])
                    models[f"{tag}/{q.stem}"]=dict(meta=stamp(q),weights=z["file"])
        draws[str(r)]=same(order)
    assert len(set(draws.values()))==len(p.SEEDS)
    return dict(models=models,banks=banks,draws=draws)


def inventory(inputs,nominal,active,static):
    # All expected prediction paths. Each hash binds its data by SHA-256.
    for panel in p.NAMES:
        n=expected(panel)
        yield panel,static/panel/"classical.json",{k:[99,n,16]for k in KINDS}
        for slot in SLOTS:
            for tick in p.MILESTONES:
                key=f"_{slot}_{tick}.json"
                yield panel,static/panel/("legacy"+key),dict(pred=[n,16])
                for k in p.NEURAL:
                    shapes=dict(pred=[99,n,16])
                    if k in RISK:shapes["risks"]=[len(MAIN),n,3,3]
                    yield panel,nominal/panel/(k+key),shapes
                for k in p.READERS:
                    tag=k+key
                    yield panel,active/panel/("order_"+tag),dict(actions=[len(DETERMINISTIC),6,n])
                    yield panel,active/panel/("pay_"+tag),dict(table=[6,45,n,16])


def link(meta,slot,method,tick,k,readers,policies,active):
    if k=="legacy":
        assert meta["code"]==CODE and meta["cell"]==p.groups()["cross"][0]
    else:
        assert meta["tick"]==tick and meta["method"]==method
        if k=="order":
            assert meta["policies"]==list(DETERMINISTIC)and meta["first_reads"]==69
            for arm in POLICY:
                key=f"{method}_{tick}/{arm}{slot}"
                assert meta["weights"][arm]==policies["models"][key]["weights"]
        else:
            assert meta["weights"]==readers["models"][f"{method}_{slot}"]["weights"]
            if k=="pay":assert meta["seal"]==stamp(active/f"order_seal{slot}.json")
            else:assert meta["slot"]==slot


def check_orders(active,slot):
    proof=active/f"order_seal{slot}.json"
    q=get(proof)
    x={panel+"/"+f.name:stamp(f)for panel in p.NAMES
       for _,_,f in decision_files(active,panel,slot)}
    assert x==q
    return stamp(proof)


def datasets(base):
    from hashlib import sha256
    results={}
    for stage,n in [(3,64),(4,8),(5,128),(6,16)]:
        raw=sha256()
        shards=[]
        total=0
        for slot in SLOTS:
            f=base/"banks"/f"data_{stage}_{slot}_8_{n}.json"
            d=get(f)
            assert (d["count"],d["slot"],d["stage"],d["blocks"])==(n,slot,stage,8)
            q=read_shard(f)
            total+=len(q)
            raw.update(q.numpy().tobytes())
            shards.append(stamp(f))
        assert total==8*8*n*128*2
        results[str(stage)]=dict(rows=total,sha=raw.hexdigest(),shards=shards)
    return results


def predictions(inputs,nominal,active,static,fits,policies,shards,full=True):
    hashes={}
    calibrations={}
    order={}
    obs={}
    for panel in p.NAMES:
        x,t,obs[panel]=bundle(inputs,panel)
        assert len(x)==expected(panel)
    for slot in SLOTS:
        order[str(slot)]=check_orders(active,slot)
        for tick in p.MILESTONES:
            for m in RISK:
                f=nominal/"calibration"/f"{m}_{slot}_{tick}.json"
                q=get(f)
                assert q["horizon"]==0 and q["coverage"]==p.COVERAGE
                assert q["n"]==shards["6"]["rows"] and q["bank"]==shards["6"]["sha"]
                assert q["file"]==fits["models"][f"{m}_{slot}"]["weights"]
                assert len(q["mult"])==3 and np.all(np.asarray(q["mult"])>0.)
                calibrations[f.stem]=stamp(f)
    sizes=0
    for panel,f,shapes in inventory(inputs,nominal,active,static):
        a=get(f)
        assert a["source"]==obs[panel] and set(a["values"])==set(shapes)
        token=f.stem.split("_")
        if token!=["classical"]:
            if len(token)==3:
                m,s,t=token
                k="legacy" if m=="legacy"else "predict"
            else:k,m,s,t=token
            link(a,int(s),m,t,k,fits,policies,active)
        for name,item in a["values"].items():
            assert item["shape"]==shapes[name]and item["file"]==f.stem+"_"+name+".npy"
            assert item["dtype"]==("|u1"if name=="actions"else"<f4")
            if full:
                x=verified(f.parent,item)
                if name=="actions":assert x.max()<45
                if name=="risks":
                    assert np.all((x[...,0]>=0.)&(x[...,0]<=1.)&(x[...,2]>=0.))
                if not np.isfinite(x).all():raise ValueError(f)
            sizes+=(f.parent/item["file"]).stat().st_size
        key=panel+"/"+f.name
        assert key not in hashes
        hashes[key]=stamp(f)
        if len(hashes)%500==0:print("checked",len(hashes),sizes,flush=True)
    return dict(files=hashes,bytes=sizes,inputs=obs,calibrations=calibrations,orders=order)


def seal(output,inputs,base,more,design,nominal,active,static):
    from .budget import configure
    configure()
    key=protocol_digest()
    if key!="5d5c6fffbe6d4958b581b4c868e834ef2dd03e6430cc4014e1c1910a10c2e6a8":
        raise ValueError("unexpected protocol")
    shards=datasets(base)
    print("shards",flush=True)
    chosen=selected(base,more)
    fits=readers(base,more,chosen)
    assert chosen["training"]==shards["3"]["sha"]
    assert fits["training"]==shards["5"]["sha"]
    policies=selectors(design)
    print("trained",len(fits["models"]),len(policies["models"]),flush=True)
    pred=predictions(inputs,nominal,active,static,fits,policies,shards)
    record=dict(protocol=key,shards=shards,tuning=chosen,fits=fits,policies=policies,predictions=pred)
    put(output,record)
    print("sealed",stamp(output),"files",len(pred["files"]),"bytes",pred["bytes"],flush=True)
    return record


if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks require assertions enabled")
    seal(*map(Path,sys.argv[1:]))
