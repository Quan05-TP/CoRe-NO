"""Blind H17 archive. Use byte identities and exterior signals only."""
from pathlib import Path
import sys,json,re
import numpy as np
from observatory.h15.ranges import read,sha,write,npfile
from observatory.h16 import cases

SEED=623452
PLANS=cases.PLANS
SIZES=(200,200,200,484)
N=sum(SIZES)
def doc(path):return json.loads(path.read_bytes())

def previous(h14,h15,h16):
    old=cases.previous(h14,h15)
    proof=doc(h16/"index/manifest.json")
    a={q["initial"]for k,q in proof["entries"].items()if k.startswith("sound/")}
    if len(a)!=800 or len(old)!=624 or old&a:raise ValueError("startup audit")
    return a|old

def exterior(root,archive,key):
    from . import confined
    f=root/archive
    meta=doc(f/"proof"/(key+".json"))
    src=f/"cache"/(key+".npz")
    if meta["input"]!=sha(src.read_bytes()):raise ValueError(key)
    d=read(src)
    if tuple(d["lag"])!=confined.LAGS:raise ValueError("lag order")
    if set(d)!=(set(("x","lag","t"))if archive=="confined"else {"x","lag"}):raise ValueError("fields")
    return meta,cases.columns(d,confined.LAGS)

def items(root):
    from . import confined,materials
    for spec in materials.files():
        key=spec["name"]
        q,z=exterior(root,"materials",key)
        if any(q[k]!=v for k,v in spec.items()):raise ValueError("pressure inventory")
        yield "materials",key,q,z
    names=sorted(confined.inventory(root))
    if len(names)!=22:raise ValueError("condition set")
    seen=set()
    for name in names:
        if not re.fullmatch("RB_[0-9.e]+_[0-9.]+",name):raise ValueError("unsafe archive")
        entry=doc(root/"confined/index"/(name+".json"))
        if entry["revision"]!=confined.REV or entry["directory"]in seen:raise ValueError("duplicate file")
        seen.add(entry["directory"])
        for end in confined.CUTOFF:
            key=name+"_"+str(end)
            q,z=exterior(root,"confined",key)
            if q["directory"]!=entry["directory"]or q["name"]!=name or q["position"]!=end:
                raise ValueError("archive identity")
            if [r[0]for r in q["frames"]]!=[end-h for h in (*confined.LAGS,-1,-2)]:
                raise ValueError("temporal order")
            yield "confined",key,q,z

def permutation():return np.random.default_rng(SEED).permutation(N)

def export(root,h14,h15,h16):
    from . import confined
    old=previous(h14,h15,h16)
    used=set()
    records={}
    inputs={name:[]for name in PLANS}
    for family,key,proof,z in items(root):
        if family=="materials":
            identity=proof["initial"]
            if identity in old|used:raise ValueError("pressure overlap "+key)
            used.add(identity)
        if key in records:raise ValueError("duplicate case")
        records[key]=proof
        for name in PLANS:inputs[name].append(z[name])
    if len(used)!=600 or len(records)!=N:raise ValueError("incomplete")
    index=root/"cohort.json"
    write(index,dict(entries=records,sizes=SIZES,prior=len(old),unique_pressure=len(used),
                     runs=22,windows=len(confined.CUTOFF)))
    ledger={}
    for name in PLANS:
        x=np.vstack(inputs[name])[permutation()]
        if x.shape!=(N,75)or x.dtype!=np.float32 or not np.isfinite(x).all():
            raise ValueError("reading count")
        if len(np.unique(x,axis=0))!=N:raise ValueError("repeated observations")
        for label,a in ((name,x),("pilot",x[:,:16])):
            f=root/"blind"/(label+".npz")
            npfile(f,x=a)
            ledger[label]=sha(f.read_bytes())
    path=root/"blind/manifest.json"
    write(path,dict(queries=ledger,identity=sha(index.read_bytes()),n=N))
    print("Registered",N,len(used),len(old),sha(path.read_bytes()),flush=True)

if __name__=="__main__":export(*map(Path,sys.argv[1:5]))
