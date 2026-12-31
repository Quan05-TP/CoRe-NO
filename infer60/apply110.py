"""Public addendum. Only the five extra measurement packets can be read.

Use existing estimators with a separate directory, decision key and
inventory. The input adapter is process-local. No response file is read.
"""
from pathlib import Path
import sys,time,torch,numpy as np
from . import packet96 as d,common96 as c,state105 as state,donor106 as donor
from . import final106 as final
from .registry import ar,save

INV="d7d4bd5430bc02ab9e7fca91d7d81e53512d47b26b09f12a91ef4077ea35ec37"
KEY91="67e0b44d68e5d688aa0aa10d424a36d5a0c343c408d555e10163a3de50c559c3"
LABELS=("Actuated","Bump","Forced","Interface","Shock")
ROOT="pred110a"
PICK="actions110a"
LOCK="4165197e77ace11f0e425908f2c0d4a60b32971bf6a68bd58531c2e660da9bf8"


def plans(home):
    for row in d.studies(home,"public"):yield "public",*row


def configure():
    # Configure all consumers of the common packet API together.
    d.KEYS={"public":INV}
    d.ROOTS={"public":"release110a"}
    d.LABELS=LABELS
    d.PICK=PICK
    d.plans=plans
    c.ROOT=ROOT
    c.LOCK=LOCK


def lock(home):
    configure()
    (home/PICK).mkdir(exist_ok=True)
    result={}
    for group,tag,g,n,t,sha in plans(home):
        action=np.zeros((n,t),dtype="u1")
        f=home/PICK/(tag+".npz")
        if f.exists():
            k=ar.stamp(f)
            record=ar.load(f,k)
            assert set(record)=={"choice"}and np.array_equal(record["choice"],action)
            assert record["choice"].dtype==action.dtype
        else:k=save(f,choice=action)
        assert tag not in result
        result[tag]=dict(action=k,group=group,gap=g,n=n,t=t,instrument=sha)
    assert len(result)==10
    for g in d.GAPS:
        rows=[v for v in result.values()if v["gap"]==g]
        assert sum(v["n"]*v["t"]for v in rows)==6420
        assert sum(v["n"]for v in rows)==690
    f=home/PICK/d.SELECTION
    data=dict(decisions=result,inventories=d.KEYS,price=75,history=4060,layout="Dense")
    if not f.exists():ar.put(f,data)
    assert ar.get(f)==data
    print("locked",ar.stamp(f),flush=True)


def run(home,i,role):
    configure()
    assert ar.stamp(home/PICK/d.SELECTION)==LOCK
    assert 0<=i<8
    if role in state.MODES:state.run(ROOT,i,home,(role,))
    elif role=="donor":donor.run(ROOT,i,home)
    elif role=="last":final.run(ROOT,i,home)
    else:c.run(ROOT,home,i,role,KEY91,8)


if __name__=="__main__":
    role,path,*args=sys.argv[1:]
    if role=="lock":lock(Path(path))
    else:run(Path(path),int(args[0]),role)
