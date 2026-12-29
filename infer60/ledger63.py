"""Lock the same pre-existing checkpoints on the pressure and boiling transfer study."""
import numpy as np
from .ledger62 import (ar,checked,table,thefile,PRIOR,TICKS,SLOTS,save,SEEDS,ORIGINAL,TRAINED,
                       weights,units,GAP,MODEL as EARLY,STRATEGY as PLANS,REGISTER as HISTORY,
                       locked as previous)
from .steward63 import UNITS,PANELS,ORIGIN as SPLIT
from .subspace63 import PRIMARY,READERS,POLICY,RULES

REGISTER="53bf72066bdad6269a12096d14b450585d68b67b26e12fcad9381564260bd4f0"
BASE_LOCK="207c900060061f364c90276ce4cd1a982dc29bc73f5a054877a1166433330152"
BUDGET="894d76ee6f3507a4dcfc9a6dc7a8dfa5bad9d943acf7bed1cba141c5bf509ae2"
CHOICE="orders63a"
FORE="forecast63a"
RED="reduce63a"
STATS="stats63a"
REPORT="report63a"
MODEL=READERS+EARLY
STRATEGY=RULES+PLANS
EXPANDED=STRATEGY+("Uniform","Matched","Hindsight")
COUNTS=dict(zip(PANELS,(6144,1680,1680,1200,3072,3072,960)))
assert len(set(MODEL))==len(MODEL)==79 and len(set(STRATEGY))==len(STRATEGY)==72
assert MODEL[0]==PRIMARY and STRATEGY[0]==POLICY and "Old_Tangent" in STRATEGY


def split(home):
    doc=checked(home/SPLIT/"manifest.json",REGISTER)
    assert doc["gap"]==GAP and doc["duplicates"]==[]
    assert doc["previous"]==HISTORY
    reg=doc["panels"]
    for p in PANELS:
        d=reg[p]
        assert d["groups"]==UNITS[p] and d["count"]==COUNTS[p]
        f=home/SPLIT/(p+".json")
        assert ar.stamp(f)==d["origin"]
        assert len(d["records"])==UNITS[p]
    return reg


def pilot(home,p,reg):
    data=ar.load(thefile(home/"pilot63a",p),reg[p]["pilot"])
    assert set(data)=={"v"} and data["v"].shape==(COUNTS[p],27)
    return data["v"]


def commit(home):
    reg=split(home)
    past=previous(home,BASE_LOCK)
    assert past["budget"]==BUDGET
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
            assert set(q)=={"picks","criteria"}
            assert q["criteria"].shape==(COUNTS[p],len(RULES),6)
            assert np.isfinite(q["criteria"]).all()
            assert (picks[:,:,:len(RULES)]==q["criteria"].argmin(2)[None]).all()
            for j in range(2):
                const=picks[j,:,:].take(indices=[STRATEGY.index(a)for a in
                      ("Even","Angular","Dense","Back","Long","Old")],axis=1)
                assert (const==np.arange(6)).all()
        assignments[str(slot)]=s
    assert len(all_rows)==992
    budget=folder/"budget.csv"
    table(budget,all_rows)
    assert ar.stamp(budget)==BUDGET and past["trained"]==clocks
    path=folder/"lock.json"
    ar.put(path,dict(split=REGISTER,reference=BASE_LOCK,original=ORIGINAL,readers=MODEL,policies=STRATEGY,
             trained=clocks,budget=ar.stamp(budget),trials=evidence,tickets=assignments,
             clocks=TICKS))
    print("lock",ar.stamp(path),len(all_rows),ar.stamp(budget),flush=True)


def locked(home,key):
    d=checked(home/CHOICE/"lock.json",key)
    assert d["split"]==REGISTER and d["original"]==ORIGINAL
    assert tuple(d["readers"])==MODEL and tuple(d["policies"])==STRATEGY
    assert d["reference"]==BASE_LOCK and d["budget"]==BUDGET
    assert tuple(d["clocks"])==TICKS
    assert ar.stamp(home/CHOICE/"budget.csv")==d["budget"]
    return d


def sealed(home,key):
    d=checked(home/FORE/"sealed.json",key)
    assert d["split"]==REGISTER and d["models"]==list(MODEL)
    return d,locked(home,d["lock"])
