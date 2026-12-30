"""The only manifest accepted by the H66 evaluation. Layouts have common charges."""
import numpy as np
from reach53.aperture import N,NAMES,GAPS as ADDRESS
from reach53.horizon_orders import rule_names
from .field66 import SPLIT,DATA as PANELS,GAPS,UNITS,REGISTER as PREVIOUS
NATURAL=PANELS
from .registry import ar,table,save,checked,thefile,SLOTS,TICKS,SEEDS,LINEAR as ORIGINAL_LINEAR
from .ledger62 import units
from . import match66,learn66,layer66,select66
from .geometry import APPRAISAL,NEW as BOUNDARY
from .subspace63 import READERS as WAVE,RULES as DIAMETER
from .layer66 import PRIMARY as POLICY,LEARN
from .select66 import PRIMARY,TRAIN

REGISTER="ef13e3c780a4c39ca3d665f821ddb15831726cc5aa774c1c2e40d6457067ce58"
COUNTS=dict(zip(PANELS,(3200,3600,2016)))
EXCLUDED=dict(zip(PANELS,(0,0,1584)))
ORD="orders66a"
FORE="forecast66a"
REF="linear66a"
RED="reduce66a"
INDEPENDENT="audit66a"
STATS="stats66a"
REPORT="report66a"

# Distinguish the original analytic covariance average from the learned
# distribution mean ablation. Never silently overwrite duplicate names.
LINEAR=tuple("KernelLawMean" if k=="LawMean"else k for k in ORIGINAL_LINEAR)
TRAINED=TRAIN+match66.REFERENCE
MODEL=TRAINED+LINEAR+BOUNDARY+WAVE
ANALYTIC=rule_names()+APPRAISAL+DIAMETER
STRATEGY=LEARN+NAMES+("Source",)+ANALYTIC
EXPANDED=STRATEGY+("Uniform","Matched","Hindsight")
assert MODEL[0]==PRIMARY and STRATEGY[0]==POLICY
assert len(set(MODEL))==len(MODEL)==77 and len(LINEAR)==14
assert len(set(STRATEGY))==len(STRATEGY)==45 and len(EXPANDED)==48
assert GAPS==(14,4) and tuple(ADDRESS)==(4,8,14)


def split(home):
    d=checked(home/SPLIT/"manifest.json",REGISTER)
    assert tuple(d["gaps"])==GAPS and d["previous"]==PREVIOUS
    reg=d["panels"]
    assert set(reg)==set(PANELS)
    for p in PANELS:
        r=reg[p]
        assert r["count"]==COUNTS[p]==sum(r["members"])
        assert len(r["members"])==UNITS[p] and min(r["members"])>0
        assert r["excluded"]==EXCLUDED[p]
        assert ar.stamp(home/SPLIT/(p+".json"))==r["origin"]
    return reg


def pilots(home,p,reg):
    h=ar.load(thefile(home/"pilot66a",p),reg[p]["pilot"])
    q=h["v"]
    assert set(h)=={"v"}and q.shape==(COUNTS[p],len(GAPS),27)
    assert q.dtype==np.float32 and np.isfinite(q).all()
    return q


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
        d=match66.verify(home,slot,k)
        records.append(row(slot,"read","both",k,d,d["source"],d["actions"]))
    assert len({(r["source"],r["assignments"],r["batch_hash"])for r in records})==1
    trials=[]
    for t in TICKS:
        q,models=learn66.audit(home,slot,t)
        trials.append(dict(slot=slot,**q))
        for k in LEARN:
            d,_=models[k]
            records.append(row(slot,"choose",t,k,d,q["source"],q["trial"]))
    assert len({q["source"]for q in trials})==1
    assert len({r["batch_hash"]for r in records if r["stage"]=="choose"})==1
    return records,trials


def tag(g,p):return f"g{g}_{p}"


def state(home,slot,t):
    models,default=learn66.restore_all(home,slot,t)
    return models,default


def locked(home,key):
    q=checked(home/ORD/"locked.json",key)
    assert q["split"]==REGISTER and tuple(q["strategy"])==STRATEGY and tuple(q["model"])==MODEL
    assert tuple(q["gaps"])==GAPS and tuple(q["seeds"])==SEEDS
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
