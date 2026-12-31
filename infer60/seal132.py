"""Check prediction files and seal all 617 outputs prior to answer access."""
from pathlib import Path
import sys,time,numpy as np
from . import read132 as m,seal107 as first
from .registry import ar
spec=m.spec
d=m.d
c=m.c
FILE="lock132.json"
READERS=617
FILES=1420


def readers(home):
    names=first.names(home)+m.NAMES
    assert len(names)==len(set(names))==READERS and m.MAIN in names
    return names


def locks(home):
    keys=m.keys(home)
    root=home/spec.ROOT
    assert (root/"reader.key").read_text().strip()==keys[118]
    weight=ar.stamp(home/m.tr.SELECTION/"weights.json")
    assert (root/"policy.key").read_text().strip()==weight
    book=ar.get(home/m.tr.SELECTION/"weights.json")
    assert len(book["models"])==432 and book["sources"]==list(m.tr.d.TRAIN)
    assert book["ledger"]==ar.stamp(home/m.tr.SELECTION/"ledger.csv")
    for k,sha in book["models"].items():
        assert ar.stamp(home/m.tr.SELECTION/k)==sha
    return {str(k):v for k,v in keys.items()},weight


def proof(home,row,k,clk,role,keys,weight):
    group,tag,g,n,t,sha=row
    root=home/spec.ROOT
    f=d.path(root,group,tag,role,k,clk)
    stamp=ar.stamp(f.with_suffix(".json"))
    meta,x=d.load(f,spec.LOCK,sha)
    assert meta["slot"]==k and meta["clock"]==clk and ar.stamp(f.with_suffix(".json"))==stamp
    assert x["pred"].dtype==np.float64 and all(np.isfinite(v).all()for v in x.values())
    if role=="full":
        assert meta["weights"]==keys and tuple(meta["names"])==m.RAW
        assert x["anchor"].shape==(n,t+20,16)
    else:
        assert role=="new" and meta["model"]==weight and tuple(meta["names"])==m.NAMES
        assert x["diagnostic"].shape==(n,t,len(m.DIAG))
        assert tuple(meta["details"])==m.DIAG
        assert (x["diagnostic"][...,m.DIAG.index("scale")]>0.).all()
        assert (x["diagnostic"][...,m.DIAG.index("predicted")]>=0.).all()
    assert x["pred"].shape==(n,t,len(meta["names"]),16)
    return f.relative_to(root).as_posix(),dict(metadata=stamp,digest=meta["digest"])


def create(home,revision):
    spec.configure()
    assert len(revision)==40 and all(a in "abcdef0123456789"for a in revision)
    root=home/spec.ROOT
    start=time.time()
    keys,weight=locks(home)
    labels=readers(home)
    assert ar.stamp(home/spec.PICK/d.SELECTION)==spec.LOCK
    records={}
    for row in d.plans(home):
        p=row[1]
        item=first.part(home,row)
        files=item["files"]
        extra=dict(proof(home,row,k,clk,r,keys,weight)
                for k in first.SLOTS for clk in d.CLOCKS for r in ("full","new"))
        assert len(extra)==48
        files.update(extra)
        assert len(files)==142
        records[p]=item
        print("verified",p,len(files),round(time.time()-start,2),flush=True)
    index={k for value in records.values()for k in value["files"]}
    assert len(index)==FILES and len(records)==10
    assert index=={f.relative_to(root).as_posix()for f in (root/"public").glob("*/*.npz")}
    assert index=={f.with_suffix(".npz").relative_to(root).as_posix()for f in (root/"public").glob("*/*.json")}
    doc=dict(revision=revision,records=records,old=first.KEYS,keys=keys,adapt=weight,
             inputs=d.KEYS,decisions=spec.LOCK,primary=m.MAIN,clock="time",readers=labels)
    ar.put(root/FILE,doc)
    print("sealed",READERS,FILES,ar.stamp(root/FILE),flush=True)


def get(home,sha):
    spec.configure()
    f=home/spec.ROOT/FILE
    assert ar.stamp(f)==sha
    doc=ar.get(f)
    keys,weight=locks(home)
    assert doc["keys"]==keys and doc["adapt"]==weight
    assert doc["old"]=={str(k):v for k,v in first.KEYS.items()}
    assert doc["inputs"]==d.KEYS and doc["decisions"]==spec.LOCK
    assert tuple(doc["readers"])==readers(home)and doc["primary"]==m.MAIN
    assert len(doc["records"])==10 and doc["clock"]=="time"
    return doc


if __name__=="__main__":
    path,rev=sys.argv[1:]
    create(Path(path),rev)
