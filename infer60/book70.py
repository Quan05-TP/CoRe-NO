"""H70 public address and weight book. No query-specific side channels."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from reach53.aperture import N,NAMES,design
from reach53.budget import clock,configure
from . import book69 as past,replay69 as replay,well69 as well,holdout70 as db
from . import decision70 as policy,ask70 as ask,exterior70 as ex,hull70 as head
from . import pay70 as meta,mechanics70 as bank,episodes69 as data
from .registry import ar,SLOTS,TICKS,checked,save,thefile,table
from .grid68 import GAPS,source_book,prices

REGISTER="4771e77cd87ccfd8a69b0cff3008ac11aeca4c534ac837e19d2711bfed639bcc"
WELL="71d9ee58217122c51b28ff3b9bff1518851bae5f555b474faa69882f8138a799"
OLD="0c25ead97748477af835d9159d82ac128ca1580cbcc13c38803c501f1ab183ee"
SUPPORT="support70a"
PURCHASE="orders70a"
REFERENCE="reference70a"
FORECAST="read70a"
RED="reduce70a"
AUDIT="audit70a"
STATS="stats70a"
REPORT="report70a"
PRIMARY=db.NAMES
ADDITIONAL=well.PANELS
FRESH=PRIMARY+ADDITIONAL
PANELS=FRESH+past.PANELS
RUNS=dict(zip(FRESH,db.N+well.COUNTS),**past.RUNS)
STEPS={p:len(db.END[p])if p in PRIMARY else len(well.END)if p in ADDITIONAL else
       len(past.GRID[p][2])for p in PANELS}
HOLES={p:9 if p=="Geometry"else 6 for p in PANELS}
COUNTS={p:RUNS[p]*STEPS[p]*HOLES[p]for p in PANELS}
PLANS=tuple((p,g)for p in PANELS for g in GAPS)
EXTRA_PLANS=tuple((p,g)for p in FRESH for g in GAPS)
CORE=head.HEADS
SOLVERS=tuple("Num"+k for k in bank.MODELS)
CONTROLS=("CrossIncrement","CrossPhase","NumStack","NumScreen","DropPair","UniformHull","ProxyHull")
NEW=CORE+SOLVERS+CONTROLS
READERS=NEW+past.READERS
SELECT=policy.STRATEGIES+policy.EXTRA
PRIOR_RULES=tuple('H69'+k if k in SELECT else k for k in past.ACTIONS)
ACTIONS=SELECT+PRIOR_RULES
EXTRA=past.EXTRA
ALL=ACTIONS+EXTRA
FIXED=tuple(ACTIONS.index("Old"+k)for k in NAMES)
assert len(READERS)==len(set(READERS))==226 and len(ACTIONS)==len(set(ACTIONS))==99
assert COUNTS["Seismic"]==3888 and COUNTS["Geometry"]==396
assert SELECT[0]==ask.POLICY and CORE[0]==ask.HEAD


def name(p,g):return p+"_"+str(g)


def folder(home,stage,slot):
    assert stage in (PURCHASE,FORECAST,RED)and slot in SLOTS
    return home/stage/str(slot)


def path(home,stage,slot,t,p,g):
    assert (p,g) in PLANS and t in TICKS
    return thefile(folder(home,stage,slot),t+name(p,g))


def identities(home):
    return dict(new=checked(home/db.FOLDER/"inventory.json",REGISTER),
         replay=replay.inventory(home,WELL),prior=past.split(home))


def inventory():return dict(new=REGISTER,replay=WELL,old=OLD,prior=past.REGISTER)


def arrays(home,inv,p,g,role):
    assert role in db.ROLES and (p,g)in PLANS
    if p in PRIMARY:v=db.get(home,REGISTER,p,g,role)
    elif p in ADDITIONAL:v=well.get(home,inv["replay"],p,g,role)
    else:
        k=past.tag(g,p)
        f=thefile(home/(role+"69a"),k)
        raw=ar.load(f,inv["prior"][k][role])["v"]
        v=raw.reshape(-1,STEPS[p],*raw.shape[1:])if role!="history"else raw
    s=(COUNTS[p]//STEPS[p],STEPS[p])
    assert v.shape==dict(history=(s[0],prices("Cavity",g)["unique_history"]),pilot=(*s,27),
                       answer=(*s,16),extra=(*s,6,48))[role]
    assert np.isfinite(v).all()and v.dtype==(np.float64 if role=="answer"else np.float32)
    return v


def pilots(home,inv,p,g,device):
    pil=torch.as_tensor(arrays(home,inv,p,g,"pilot"),device=device)
    x=arrays(home,inv,p,g,"history")
    u,v=data.gather(torch.as_tensor(x,device=device),g)
    return pil,u,v


def paid(home,inv,p,g,pil):
    z=torch.as_tensor(arrays(home,inv,p,g,"extra"),device=pil.device)
    return torch.cat((pil[:,:,None].expand(-1,-1,6,-1),z),-1).contiguous()


def proof(home,slot):
    new=receipts(home,slot)
    old=replay.source(home,slot)
    seal,prior,order,legacy=past.sealed(home,OLD)
    assert old["current"]==order["slots"][str(slot)]["weights"]
    assert old["old"]==legacy["orders"][str(slot)]["weights"]
    return dict(source=old,trained=hashes(new)),new


def receipts(home,slot):
    records=[]
    def add(role,tick,name,d,stamp):
        assert d["file"]==ar.stamp(stamp.with_suffix(".pt"))
        stats=d["stats"]
        records.append(dict(slot=slot,role=role,clock=tick,model=name,
            sha=d["file"],source=d.get("key",d.get("source",d.get("trial"))),
            seed=stats["seed"],train=stats["draw"],steps=stats["used"]["time"][0],
            setup=stats["setup"],time_s=stats["used"]["time"][1],
            updates=stats["used"]["fixed"][0],fixed_s=stats["used"]["fixed"][1],
            batch=stats["batch"],lr=stats["lr"],memory=stats["peak_bytes"],
            parameters=stats["parameters"],total_s=stats["seconds"]))
    for k in bank.MODELS:add("base","both",k,*bank.verify(home,slot,k))
    for t in TICKS:
        for k in CORE:add("adapt",t,k,*meta.verify(home,slot,k,t))
        for k in policy.STRATEGIES:add("choose",t,k,*ask.record(home,slot,t,k))
    for role in ("base","adapt","choose"):
        r=[z for z in records if z["role"]==role]
        assert len({(z["train"],z["lr"],z["batch"],z["updates"],z["seed"])for z in r})==1
        for t in set(z["clock"] for z in r):
            assert len({z["source"] for z in r if z["clock"]==t})==1
    assert len(records)==42
    return records


def hashes(r):
    return {d["role"]+"/"+d["clock"]+"/"+d["model"]:d["sha"]for d in r}


def registered(home,key,stage):
    check=checked(home/stage/"seal.json",key)
    assert check["inputs"]==inventory()and tuple(check["readers"])==READERS
    assert tuple(check["actions"])==ACTIONS and check["stage"]==stage
    if stage==FORECAST:
        order=registered(home,check["parent"],PURCHASE)
        assert all(order["slots"][str(i)]["weights"]==check["slots"][str(i)]["weights"]for i in SLOTS)
    else:assert stage==PURCHASE and check["parent"]==REGISTER
    return check


def load(home,d,i,t,p,g):
    k=t+name(p,g)
    sha=d["slots"][str(i)]["files"][k]
    return ar.load(path(home,d["stage"],i,t,p,g),sha)
