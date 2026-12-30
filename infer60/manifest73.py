"""Read-only registry for precommitting each acquisition before forecasting."""
from pathlib import Path
import time
import numpy as np
from . import compare73 as c, compare72 as prev, book70 as b, measure73 as m
from .roles71 import WEIGHTS
from .registry import SLOTS,TICKS,ar,save,table,checked

ROOT="stage73"
ORDER="buy"
FORE="read"
SUP="support"
REF="reference"
STAGES=(ORDER,FORE)
SOURCES=("Guided","10um","5um")
READERS=c.NEW+prev.READERS
ACTIONS=c.SELECT+prev.ACTIONS
EXTRA=("Uniform","Matched","WithinHole","Oracle")
FIXED=tuple(ACTIONS.index("Old"+k)for k in b.NAMES)
assert len(set(READERS))==len(READERS)==265
assert len(set(ACTIONS))==len(ACTIONS)==129
assert not set(ACTIONS)&set(EXTRA)


def root(home,source,phase):
    assert source in SOURCES and phase in (ORDER,FORE,SUP,REF,"reduce","audit","repeat")
    return home/ROOT/source/phase


def raw(home,source,key):
    assert source in SOURCES
    f=home/m.ROOT/(source+".json")
    data=checked(f,key)
    assert ar.stamp(f.with_suffix(".csv"))==data["missing"]
    book=data["book"]
    assert len(book)==(12 if source=="5um"else 4)
    for label,d in book.items():
        assert label==m.tag(d["name"],d["stride"],d["gap"])
        assert source in d["name"]
        assert d["gap"]in m.GAPS
        assert d["stride"]in (1,4 if source=="Guided"else 16)
        assert d["locations"]==book[m.tag(d["name"],d["stride"],18-d["gap"])]["locations"]
        assert 0<len(d["locations"])<=36 and len(d["windows"])>0
    return book


def size(d):return len(d["locations"])*len(d["windows"])


def ordered(book):
    return sorted(book,key=lambda k:(-size(book[k]),k))


def plans(book):
    for t in TICKS:
        for k in ordered(book):yield t,k,book[k]


def location(home,source,phase,i,t,label,part=None):
    assert i in SLOTS and t in TICKS
    name=label if part is None else label+"_"+str(part)
    return root(home,source,phase)/str(i)/(t+"_"+name+".npz")


def data(home,book,d,role):
    return m.get(home,book,d["name"],d["stride"],d["gap"],role)


def seal(home,source,phase,key):
    assert phase in STAGES
    d=checked(root(home,source,phase)/"seal.json",key)
    assert d["weights"]==WEIGHTS and d["phase"]==phase and d["source"]==source
    assert tuple(d["readers"])==READERS and tuple(d["actions"])==ACTIONS
    assert len(d["slots"])==8
    if phase==ORDER:
        assert d["parent"]==d["raw"]
    else:
        e=seal(home,source,ORDER,d["parent"])
        assert d["raw"]==e["raw"]
        for n,row in d["slots"].items():assert row["weights"]==e["slots"][n]["weights"]
    return d


def weight(home,i):
    v=b.proof(home,i)[0]
    assert b.registered(home,WEIGHTS,b.PURCHASE)["slots"][str(i)]["weights"]==v
    score=prev.scores(home,i)[0]
    current=c.weights(home,i)[0]
    return dict(legacy=v,h72=score,h73=current)


def array(home,source,phase,i,t,k,rec):
    p=location(home,source,phase,i,t,k)
    w=rec["slots"][str(i)]["files"][p.stem]
    assert rec["phase"]==phase and rec["source"]==source
    return ar.load(p,w)


def reference(home,source,phase,k,method):
    assert phase in (SUP,REF)
    return root(home,source,phase)/(k+"_"+str(method)+".npz")


def receipt(p,key,wait=0):
    end=time.monotonic()+wait
    f=p.with_suffix(".json")
    while not f.exists():
        if time.monotonic()>=end:raise TimeoutError(p.name)
        time.sleep(1.)
    r=ar.get(f)
    assert r["parent"]==key and r["id"]==p.name
    return r


def forecast(home,source,phase,k,method,key):
    f=reference(home,source,phase,k,method)
    return ar.load(f,receipt(f,key,2500)["sha"])["field"]


def validate(z,n,phase):
    assert all(np.isfinite(x).all()for x in z.values())
    if phase==ORDER:
        act=z["choice"]
        assert act.dtype==np.uint8 and act.shape==(n,len(ACTIONS)) and act.max()<6
        assert np.array_equal(act[:,0],z["estimate"][:,:,7].argmin(-1))
        assert np.array_equal(act[:,ACTIONS.index("H73Experiment")],z["estimate"][:,:,0].argmin(-1))
        assert (act[:,FIXED]==np.arange(6)).all()
        assert z["estimate"].shape==(n,6,c.FORECAST)
    else:
        assert phase==FORE
        f=z["field"]
        assert f.shape==(n,6,len(READERS),16)and f.dtype==np.float64
        assert (f[:,:,READERS.index("OldZero")]==0.).all()
        a=z["audit"]
        assert a.shape==(n,6,c.AUDIT)
        w=a[:,:,:c.r.K]
        np.testing.assert_allclose(w.sum(-1),1.,atol=1.e-5)
        assert w.min()>=0 and a[:,:,c.r.K].min()>=0
        assert a[:,:,c.r.K].max()<=1.350001
