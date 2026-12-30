"""Sealed H67 protocol. Pilot and exterior history are separately priced."""
import numpy as np
from reach53.aperture import N,NAMES,GAPS as ADDRESS
from reach53.horizon_orders import rule_names
from .grid67 import (PROXIES,HISTORY,PANELS,MAIN,GRID,RUNS,GAPS,VAULT,prices,centers,source_book,
                     key,plans,gaps,tally,layout)
from .registry import ar,table,save,checked,thefile,SLOTS,TICKS,SEEDS,LINEAR as ORIGINAL_LINEAR
from .ledger62 import units
from . import match67,learn67
from .geometry import APPRAISAL,NEW as BOUNDARY
from .subspace63 import READERS as WAVE,RULES as DIAMETER
from .layer67 import PRIMARY as POLICY,LEARN
from .select67 import PRIMARY,TRAIN

REGISTER="795e232c6aa574c983a6f0f80c2eb4ae50d63a50b95ac2c528c32670d3355ad3"
SPLIT="split67a"
COUNTS={p:tally(p)for p in PANELS}
ORD="orders67a"
FORE="forecast67a"
REF="linear67a"
RED="reduce67a"
INDEPENDENT="audit67a"
STATS="stats67a"
REPORT="report67a"
LINEAR=tuple("KernelLawMean" if k=="LawMean"else k for k in ORIGINAL_LINEAR)
TRAINED=TRAIN+match67.REFERENCE
MODEL=TRAINED+LINEAR+BOUNDARY+WAVE
DESIGNS=("JointGain","WithinGain","AllGain")
ANALYTIC=rule_names()+APPRAISAL+DIAMETER+DESIGNS
STRATEGY=LEARN+NAMES+("Source",)+ANALYTIC
EXPANDED=STRATEGY+("Uniform","Matched","Hindsight")
assert MODEL[0]==PRIMARY and STRATEGY[0]==POLICY
assert len(set(MODEL))==len(MODEL)==85 and len(TRAINED)==46
assert len(set(STRATEGY))==len(STRATEGY)==45 and len(EXPANDED)==48


def tag(g,p):return key(p,g)


def edge(p):
    return {"Source":12,"Channel":16}.get(p)


def split(home):
    d=checked(home/SPLIT/"manifest.json",REGISTER)
    assert d["vault"]==VAULT
    r=d["blocks"]
    assert set(r)=={key(p,g)for p,g in plans()}
    for p,g in plans():
        s=r[key(p,g)]
        assert s["origins"]==ar.stamp(home/SPLIT/(p+".json"))
        assert (s["panel"],s["gap"],s["count"],s["runs"])==(p,g,tally(p),RUNS[p])
        assert s["layout"]==ar.sha(layout(p,g).tobytes())
        assert s["price"]==prices(p,g)
        assert s["centers"]*s["steps"]*s["runs"]==s["count"]
        assert ("history"in s)==(p in HISTORY)
    return r


def pilots(home,p,g,reg):
    k=key(p,g)
    h=ar.load(thefile(home/"pilot67a",k),reg[k]["pilot"])
    q=h["v"]
    assert set(h)=={"v"}and q.shape==(COUNTS[p],27)
    assert q.dtype==np.float32 and np.isfinite(q).all()
    return q


def history(home,p,g,reg):
    assert p in HISTORY
    k=key(p,g)
    h=ar.load(thefile(home/"history67a",k),reg[k]["history"])
    ref,x,y=source_book(p,g)
    assert reg[k]["coordinates"]==[ar.sha(a.tobytes())for a in (ref,x,y)]
    assert set(h)=={"v"} and h["v"].shape==(RUNS[p]*len(centers(p)),len(ref))
    assert h["v"].dtype==np.float32 and np.isfinite(h["v"]).all()
    responses=h["v"][:,y].astype("d")
    return h["v"][:,x],responses[:,:,1]-responses[:,:,0]


def row(slot,role,tick,name,doc,source,actions):
    s=doc["stats"]
    return dict(slot=slot,stage=role,reader_tick=tick,method=name,sha=doc["file"],
        training_seed=s["seed"],parameters=s["parameters"],init=s["init"],setup=s["setup"],
        memory=s["peak_bytes"],time_steps=s["used"]["time"][0],time_s=s["used"]["time"][1],
        fixed_steps=s["used"]["fixed"][0],fixed_s=s["used"]["fixed"][1],
        measured=s["seconds"],source=source,batch_hash=s["draw"],assignments=actions)


def receipts(home,slot):
    records=[]
    for k in TRAINED:
        d=match67.verify(home,slot,k)
        records.append(row(slot,"read","both",k,d,d["source"],d["actions"]))
    assert len({(r["source"],r["assignments"],r["batch_hash"])for r in records})==1
    trials=[]
    for t in TICKS:
        q,models=learn67.audit(home,slot,t)
        trials.append(dict(slot=slot,**q))
        for k in LEARN:
            d,_=models[k]
            records.append(row(slot,"choose",t,k,d,q["source"],q["trial"]))
    assert len({q["source"]for q in trials})==1
    assert len({r["batch_hash"]for r in records if r["stage"]=="choose"})==1
    return records,trials


def state(home,slot,t):
    models,default=learn67.restore_all(home,slot,t)
    return models,default


def locked(home,key):
    q=checked(home/ORD/"locked.json",key)
    assert q["split"]==REGISTER and tuple(q["strategy"])==STRATEGY and tuple(q["model"])==MODEL
    assert q["plans"]==[list(a)for a in plans()] and tuple(q["seeds"])==SEEDS
    for file,d in q["tables"].items():assert ar.stamp(home/ORD/file)==d
    return q


def pick(home,lock,slot,tick,g,p):
    k=tag(g,p)
    f=home/ORD/str(slot)
    h=lock["orders"][str(slot)]["files"][tick+k]
    ret=ar.load(thefile(f,tick+k),h)
    assert ret["picks"].shape==(COUNTS[p],len(STRATEGY))
    return ret


def sealed(home,proof):
    doc=checked(home/FORE/"sealed.json",proof)
    assert doc["split"]==REGISTER and tuple(doc["model"])==MODEL
    assert doc["time"]==ar.stamp(home/FORE/"latency.csv")
    return doc,locked(home,doc["lock"])


def hashlist(rows):
    return {r["stage"]+"/"+r["reader_tick"]+"/"+r["method"]:r["sha"]for r in rows}
