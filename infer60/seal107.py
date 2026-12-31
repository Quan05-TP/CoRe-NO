"""Bind the computed predictions and inputs before any test answer is read."""
from pathlib import Path
from functools import lru_cache
import sys,torch,time,numpy as np
from . import common96 as c,packet96 as d,donor106 as donor,state105 as state
from . import final106 as last,speed98 as ledger
from .registry import table,ar

REVISION="8e2021429dddca9524fc0a1cd121d18cb19dd7cc"
SEAL="seal107.json"
READERS=533
FILES=3384
SLOTS=tuple(range(8))
FIRST=tuple("Proposal_"+k for k in c.NAMES)
DUPLICATE="Reuse_Chart81_Propagate"
MAIN=last.MAIN
KEYS=ledger.KEYS


@lru_cache(None)
def neural(home):
    tags=()
    for k,mod in zip(c.VERSIONS,c.MODULES):
        file=home/mod.tune.SELECTION/"weights.json"
        assert ar.stamp(file)==KEYS[k]
        names=tuple(ar.get(file)["choice"])+(mod.ALTER if k in (80,81)else mod.ALT)
        tags+=tuple(f"N{k}_"+n for n in names)
    return tags+tuple("H89_"+k for k in c.b.NAMES)


def names(home):
    labels=FIRST+c.c.NAMES+neural(home)+last.NAMES+last.PRIOR+("Zero",)
    assert len(labels)==len(set(labels))==READERS
    assert labels.count(MAIN)==labels.count(DUPLICATE)==1
    return labels


def paths():
    for role in ("linear","common",*state.MODES):
        yield role,None,None
    for k in SLOTS:
        for clk in d.CLOCKS:
            for role in ("neural","old","donor","last"):
                if role=="old" and clk=="early":continue
                yield role,k,clk


def arrays(home,n,t):
    return dict(linear=dict(legacy=(n,t+20,len(c.c.BASIC),16),level=(n,t,26)),
        common=dict(pred=(n,t,len(c.NAMES),16)),old=dict(pred=(n,t,len(c.c.NAMES),16)),
        neural=dict(pred=(n,t,len(neural(home)),16),chart=(n,20+t,16)),
        donor=dict(proxy=(n,t+20,len(donor.NAMES),16)),
        last=dict(pred=(n,t,len(last.NAMES),16),diagnostic=(n,t,len(last.op.INFO))),
        exterior=dict(kernel=(n,t+20,len(state.kernels.NAMES),16),edge=(n,t+20,len(state.front.NAMES),16)),
        **{stage:dict(z=(n,t,6,10,16),v=(n,t,6,26),length=(n,6))for stage in state.BRANCHES})


def proof(home,row,role,k,clk):
    group,tag,g,n,t,sha=row
    root=home/c.ROOT
    f=d.path(root,group,tag,role,k,clk)
    record=f.with_suffix(".json")
    stamp=ar.stamp(record)
    doc,x=d.load(f,c.LOCK,sha)
    assert stamp==ar.stamp(record)
    if k is not None:assert (doc["slot"],doc["clock"])==(k,clk)
    classes=dict(linear=c.c.BASIC,common=c.NAMES,neural=neural(home),old=c.c.NAMES,
                 donor=donor.NAMES,last=last.NAMES)
    if role in classes:assert tuple(doc["names"])==tuple(classes[role]),role
    check=arrays(home,n,t)[role]
    assert all(x[j].shape==shape for j,shape in check.items()),(role,tag,check,{j:v.shape for j,v in x.items()})
    assert all(np.isfinite(v).all() for v in x.values())
    if "pred"in x:assert x["pred"].dtype==np.float64
    if role=="last":
        z=x["pred"]
        np.testing.assert_array_equal(z[:,:,last.NAMES.index(MAIN)],z[:,:,last.NAMES.index(DUPLICATE)])
        assert tuple(doc["details"])==last.op.INFO
    return f.relative_to(root).as_posix(),dict(metadata=stamp,digest=doc["digest"])


def part(home,row):
    group,tag,g,n,t,sha=row
    d.read(home,c.LOCK,row,"cpu")
    files=dict(proof(home,row,*p) for p in paths())
    assert len(files)==94
    return dict(group=group,instrument=sha,n=n,t=t,gap=g,files=files)


def seal(home):
    root=home/c.ROOT
    assert not (root/SEAL).exists()
    start=time.time()
    torch.set_num_threads(1)
    labels=names(home)
    data={}
    for row in d.plans(home):
        data[row[1]]=part(home,row)
        print("checked",row[1],len(data),round(time.time()-start,2),flush=True)
    assert len(data)==36 and sum(len(x["files"])for x in data.values())==FILES
    actual={f.relative_to(root).as_posix()for g in d.ROOTS for f in (root/g).glob("*/*.npz")}
    assert {k for record in data.values()for k in record["files"]}==actual
    doc=dict(revision=REVISION,decisions=c.LOCK,inputs=d.KEYS,
             weights=KEYS,readers=labels,records=data,main=MAIN,clock="time")
    ar.put(root/SEAL,doc)
    print("sealed",len(labels),FILES,ar.stamp(root/SEAL),flush=True)


def get(home,digest):
    file=home/c.ROOT/SEAL
    assert ar.stamp(file)==digest
    doc=ar.get(file)
    assert doc["revision"]==REVISION and doc["decisions"]==c.LOCK and doc["inputs"]==d.KEYS
    assert doc["weights"]=={str(k):v for k,v in KEYS.items()}
    assert tuple(doc["readers"])==names(home)and len(doc["records"])==36
    return doc


def load(home,doc,row,role,k=None,clk=None):
    group,tag,g,n,t,sha=row
    a=doc["records"][tag]
    assert (a["instrument"],a["n"],a["t"],a["gap"],a["group"])==(sha,n,t,g,group)
    f=d.path(home/c.ROOT,group,tag,role,k,clk)
    key=a["files"][f.relative_to(home/c.ROOT).as_posix()]
    assert key["metadata"]==ar.stamp(f.with_suffix(".json"))
    return ar.load(f,key["digest"])


if __name__=="__main__":
    root,home=sys.argv[1:]
    assert root==c.ROOT
    seal(Path(home))
