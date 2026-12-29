"""Immutable stage records and source budgets for the reserved flows."""
from pathlib import Path
import numpy as np
from .registry import (ar,checked,table,thefile,NEURAL,LINEAR,ACQ as PRIOR,TICKS,
                      SLOTS,ARMS as RESOLVE,CTRL,SOLVER,ORD,save,SEEDS)
from .prospect import MODEL as PREVIOUS,STRATEGY as OLD,same_weights,ORIGINAL
from .volume import VOLUME,PLANE,SPLIT,GAP,NAMES as PANELS,UNITS
from .atlas62 import ARMS,PRIMARY
from .ambiguity_policy import CANDIDATES,PRIMARY as POLICY,CONTROLS
from .acquire62 import ACQ,collection
from .train62 import DEST,verify

REGISTER="861d4e38c0bf5b5a01b956d4411aa06ea9208279f31608139308adb594a1a9c5"
CHOICE="orders62a"
FORE="forecast62a"
RED="reduce62a"
STATS="stats62a"
REPORT="report62a"
MODEL=ARMS+PREVIOUS
TRAINED=ARMS+NEURAL
STRATEGY=CANDIDATES+("Source62",)+tuple("Old_"+k if k in CONTROLS else k for k in OLD)
EXPANDED=STRATEGY+("Uniform","Matched","Hindsight")
COUNTS=dict(zip(PANELS,(1080,7992,29160,3072,3072)))
assert len(set(MODEL))==len(MODEL)==64 and len(set(STRATEGY))==len(STRATEGY)==66
assert MODEL[0]==PRIMARY and STRATEGY[0]==POLICY and "Old_Tangent"in STRATEGY


def split(home):
    doc=checked(home/SPLIT/"manifest.json",REGISTER)
    assert doc["gap"]==GAP and doc["duplicates"]==[]
    reg=doc["panels"]
    for p in PANELS:
        d=reg[p]
        assert d["groups"]==UNITS[p] and d["count"]==COUNTS[p]
        f=home/SPLIT/(p+".json")
        assert ar.stamp(f)==d["origin"]
        assert len(d["records"])==UNITS[p]
    return reg


def units(x):
    """Power-of-two conditioning per currently available packet."""
    assert x.ndim==2 and x.shape[1] in (27,75) and x.dtype==np.float32
    scale=np.ldexp(np.ones((len(x),1),"d"),np.frexp(np.abs(x).max(1,keepdims=True))[1])
    q=(x/scale).astype("f")
    assert np.isfinite(q).all()and (np.abs(q)<1.).all()
    assert np.allclose(q*scale,x,rtol=2.e-6,atol=0.)
    return q,scale


def pilot(home,p,reg):
    data=ar.load(thefile(home/"pilot62a",p),reg[p]["pilot"])
    assert set(data)=={"v"} and data["v"].shape==(COUNTS[p],27)
    return data["v"]


def weights(home,slot):
    source=same_weights(home,slot)
    def row(name,stage,t,doc,src):
        s=doc["stats"]
        return dict(seed=slot,stage=stage,reader_tick=t,method=name,sha=doc["file"],
           training_seed=s["seed"],parameters=s["parameters"],init=s["init"],setup=s["setup"],
           memory=s["peak_bytes"],time_steps=s["used"]["time"][0],time_s=s["used"]["time"][1],
           fixed_steps=s["used"]["fixed"][0],fixed_s=s["used"]["fixed"][1],
           measured=s["seconds"],source=src,batch_hash=s["draw"])
    readers=[a for a in source if a["stage"]=="read"]
    ledger=list(readers)
    old=[a for a in source if a["stage"]=="choice"]
    for k in ARMS:
        m=verify(home,slot,k)
        ledger.append(row(k,"read","both",m,m["source"]))
    assert len(ledger)==40 and len({(z["source"],z["batch_hash"])for z in ledger})==1
    banks={}
    for t in TICKS:
        meta,records=collection(home,slot,t)
        before=ar.get(home/PRIOR/t/str(slot)/"source.json")
        assert all(meta[k]==before[k]for k in ("source","clock","rows","regime"))
        original=[a for a in old if a["reader_tick"]==t]
        for k,(doc,_)in records.items():
            ledger.append(row(k,"choice",t,doc,meta["trial"]))
            assert doc["stats"]["draw"]==original[0]["batch_hash"]
        ledger.extend(dict(a,method="Old_"+a["method"],stage="frozen")for a in original)
        banks[t]=meta
    assert len(ledger)==124
    return ledger,banks


def commit(home):
    reg=split(home)
    folder=home/CHOICE
    all_rows=[]
    evidence={}
    clocks={}
    assignments={}
    for slot in SLOTS:
        rows,extra=weights(home,slot)
        all_rows.extend(rows)
        evidence[str(slot)]=extra
        s=ar.get(folder/str(slot)/"order.json")
        assert s["split"]==REGISTER and s["slot"]==slot
        ref={r["method"]:r["sha"]for r in rows if r["stage"]=="read"}
        assert set(ref)==set(TRAINED)
        for t in TICKS:
            assert s["models"][t]=={r["method"]:r["sha"]for r in rows if r["reader_tick"]==t}
        clocks[str(slot)]=ref
        for p in PANELS:
            pilot(home,p,reg)
            q=ar.load(thefile(folder/str(slot),p),s["files"][p])
            picks=q["picks"]
            assert picks.shape==(2,COUNTS[p],len(STRATEGY))and picks.max()<6
            assert set(q)=={"picks","bound","mean","advice"}
            for j in range(2):
                const=picks[j,:,:].take(indices=[STRATEGY.index(a)for a in
                      ("Even","Angular","Dense","Back","Long","Old")],axis=1)
                assert (const==np.arange(6)).all()
        assignments[str(slot)]=s
    assert len(all_rows)==992
    budget=folder/"budget.csv"
    table(budget,all_rows)
    path=folder/"lock.json"
    ar.put(path,dict(split=REGISTER,original=ORIGINAL,readers=MODEL,policies=STRATEGY,
             trained=clocks,budget=ar.stamp(budget),trials=evidence,tickets=assignments,
             clocks=TICKS))
    print("lock",ar.stamp(path),len(all_rows),ar.stamp(budget),flush=True)


def locked(home,key):
    d=checked(home/CHOICE/"lock.json",key)
    assert d["split"]==REGISTER and d["original"]==ORIGINAL
    assert tuple(d["readers"])==MODEL and tuple(d["policies"])==STRATEGY
    assert tuple(d["clocks"])==TICKS
    assert ar.stamp(home/CHOICE/"budget.csv")==d["budget"]
    return d


def sealed(home,key):
    d=checked(home/FORE/"sealed.json",key)
    assert d["split"]==REGISTER and d["models"]==list(MODEL)
    return d,locked(home,d["lock"])
