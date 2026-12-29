"""Shared read-only checks for artifacts on the supercomputer."""
from pathlib import Path
import csv,io,time
import numpy as np
from reach53 import archive as ar
from reach53.horizon_forecast import LINEAR
from reach53.horizon_orders import rule_names
from reach53.aperture import GAPS,NAMES,N
from .fit import CONTROL,SEEDS,TICKS,check
from .solver import ARMS,PRIMARY
from .decision import ORDERS,METHODS,MAIN
from .data import PANELS,STEMS,gaps,count
from .train_policy import record

NEURAL=ARMS+CONTROL
READERS=NEURAL+LINEAR
CHOICES=ORDERS+rule_names()
ACTIONS=CHOICES+("Uniform","Matched","Hindsight")
assert len(READERS)==len(set(READERS))==42 and len(CHOICES)==len(set(CHOICES))==37
assert READERS[0]==PRIMARY and CHOICES[0]==MAIN
ACQ="choice60a"
SOLVER="solver60a"
CTRL="ctrl60b"
ORD="orders60a"
PRED="fore60a"
OBS="split60a"
RED="reduce60a"
SUMMARY="report60a"
COSTS=("center","full")
SLOTS=tuple(range(8))


def table(file,rows):
    rows=list(rows)
    out=io.StringIO()
    q=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    q.writeheader()
    q.writerows(rows)
    ar.write(file,out.getvalue().encode())


def allfits(home,slot):
    ledger=[]
    def fields(name,stage,tick,doc,src):
        s=doc["stats"]
        return dict(seed=slot,stage=stage,reader_tick=tick,method=name,sha=doc["file"],
            training_seed=s["seed"],parameters=s["parameters"],init=s["init"],setup=s["setup"],
            memory=s["peak_bytes"],time_steps=s["used"]["time"][0],time_s=s["used"]["time"][1],
            fixed_steps=s["used"]["fixed"][0],fixed_s=s["used"]["fixed"][1],
            measured=s["seconds"],source=src,batch_hash=s["draw"])
    draws=set()
    stamps={}
    for name in NEURAL:
        base=home/(SOLVER if name in ARMS else CTRL)
        doc,_=check(base,slot,name)
        draws.add((doc["source"],doc["actions"],doc["stats"]["draw"]))
        ledger.append(fields(name,"read","both",doc,doc["source"]))
        stamps[name]=doc["file"]
    assert len(draws)==1
    for tick in TICKS:
        d=home/ACQ/tick/str(slot)
        meta=ar.get(d/"source.json")
        assert meta["clock"]==tick and meta["reader"]==stamps[PRIMARY]
        paired=set()
        for name in METHODS:
            doc,_=record(d,slot,name)
            assert doc["trial"]==meta["trial"]
            paired.add(doc["stats"]["draw"])
            ledger.append(fields(name,"choice",tick,doc,doc["trial"]))
        assert len(paired)==1
    return ledger


def thefile(folder,p):
    return folder/(p+".npz")


def checked(path,key):
    assert key and ar.stamp(path)==key,str(path)
    return ar.get(path)


def split(home,key):
    doc=checked(home/OBS/"manifest.json",key)
    assert doc["eligible"] and not doc["overlap"]["repeated_sequence"]
    assert set(doc["panels"])==set(PANELS)
    return doc["panels"]


def audit(home):
    q=home/OBS/"manifest.json"
    key=ar.stamp(q)
    s=split(home,key)
    initial={}
    sequence=set()
    flags=[]
    shared=[]
    composition={}
    for p in PANELS:
        files=checked(home/OBS/(p+".json"),s[p]["source"])
        assert len(files)==count(p)
        assert s[p]["windows"]==count(p)*(300 if p=="Maxwell"else 54)
        seed=[]
        for i,file in enumerate(files):
            assert file["unit"]==i and file["stem"]==p
            proof=file["proof"]
            if "seed"in proof:seed.append(proof["seed"])
            for j,h in enumerate(proof["initial"]):
                if h in initial:
                    prev=initial[h]
                    shared.append((prev,(p,i,j)))
                    if prev[1:]!=(i,j)or p=="Maxwell" or prev[0]=="Maxwell":
                        flags.append((prev,(p,i,j)))
                initial[h]=(p,i,j)
            for h in proof["block"]:
                assert h not in sequence
                sequence.add(h)
        composition[p]=dict(units=len(files),distinct_seeds=len(set(seed)),
                            distinct=s[p]["distinct_start"],records=s[p]["records"])
    info=dict(key=key,initials=len(initial),repeated=len(shared),flags=flags,panels=composition,
              seq=len(sequence))
    print("records",info["seq"],"start",len(initial),"shared",len(shared),
          "nonaligned",len(flags),key,flush=True)
    print("composition",composition,flush=True)
    ar.put(home/OBS/"audit.json",info)
    return info


def valid(home,key):
    doc=ar.get(home/OBS/"audit.json")
    assert doc["key"]==key and not doc["flags"]
    return split(home,key)


def snapshot(home,lock):
    rec=checked(home/ORD/"locked.json",lock)
    assert (rec["readers"],rec["choices"])==(list(READERS),list(CHOICES))
    valid(home,rec["split"])
    return rec


def sealed(home,key):
    rec=checked(home/PRED/"sealed.json",key)
    order=snapshot(home,rec["lock"])
    assert order["split"]==rec["split"]
    return rec,order


def save(path,**items):
    """Uncompressed IO for many large predictions. Publish atomically."""
    assert all(not v.dtype.hasobject and np.isfinite(v).all() for v in items.values())
    buf=io.BytesIO()
    np.savez(buf,**items)
    content=buf.getvalue()
    ar.write(path,content)
    return ar.sha(content)


def names(home,slot,method):
    if method in NEURAL:
        key=home/(CTRL if method in CONTROL else SOLVER)
        return key,check(key,slot,method)[0]["file"]
    raise ValueError(method)
