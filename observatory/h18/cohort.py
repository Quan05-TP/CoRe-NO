"""Assemble the H18 blind design. Never open a file of hidden responses here."""
from pathlib import Path
import sys,json
import numpy as np
from observatory.h15.ranges import read,sha,write,npfile
from observatory.h16 import cases
from observatory.h17 import cohort as prior
from observatory.h17.confined import LAGS

SEED=741485
PLANS=cases.PLANS
SIZES=(200,200,200,200,160,152)
N=sum(SIZES)
doc=prior.doc

def previous(h14,h15,h16,h17):
    old=prior.previous(h14,h15,h16)
    a=doc(h17/"cohort.json")["entries"]
    u={r["initial"] for r in a.values()if "initial"in r and r.get("group")in
       ("inclusions","discontinuous","maze")}
    if len(u)!=600 or u&old:raise ValueError("previous pressure archive")
    drivers=[k for folder in ("train","test")for f in (h16/"proof"/folder).glob("therm*.json")
             for k in doc(f)["drivers"]]
    if len(set(drivers))!=240:raise ValueError("driver history")
    return old|u,set(drivers)

def roster():
    from . import pressure,smoke,volume,forced
    for p in pressure.files():
        yield "materials",p["name"],1,p
    for i in forced.SHARDS:
        yield "forced","train/therm"+str(i),5,dict(split="train",source=f"data/train-{i:05d}-of-00200.parquet")
    for i in range(20):
        yield "volume",str(i),len(volume.sites()),dict(episode=i)
    for item in smoke.ITEMS:
        for i in range(smoke.N):
            yield "smoke",item+"_"+str(i),1,dict(episode=i,archive=item)

def items(root):
    for group,key,n,spec in roster():
        d=root/group
        p=doc(d/"proof"/(key+".json"))
        if any(p[k]!=v for k,v in spec.items()):raise ValueError(key)
        f=d/"cache"/(key+".npz")
        if sha(f.read_bytes())!=p["input"]:raise ValueError("history hash")
        raw=read(f)
        if group=="forced":
            if set(raw)!={"x","t"}or raw["t"].shape!=(5,25)or not (np.diff(raw["t"],axis=-1)>0).all():
                raise ValueError("time")
            lag=tuple(range(24,-1,-1))
        else:
            if set(raw)!={"x","lag"}or tuple(raw["lag"])!=LAGS:raise ValueError("range")
            lag=LAGS
        z=cases.columns(raw,lag)
        if any(len(v)!=n for v in z.values()):raise ValueError("size")
        yield group,key,n,p,z

def permutation():return np.random.default_rng(SEED).permutation(N)


def export(root,h14,h15,h16,h17):
    a,b=previous(h14,h15,h16,h17)
    prev=dict(materials=a,forced=b,smoke=set(),volume=set())
    seen={k:set()for k in prev}
    inp={name:[]for name in PLANS}
    entries={}
    for group,key,n,p,z in items(root):
        ids=p["drivers"] if group=="forced"else [p["start"if group=="volume"else "initial"]]
        for x in ids:
            if x in prev[group]or x in seen[group]:raise ValueError("duplicate "+key)
            seen[group].add(x)
        sid=group+"/"+key
        if sid in entries:raise ValueError("inventory")
        entries[sid]=dict(n=n,record=p)
        for name in PLANS:inp[name].append(z[name])
    counts={k:len(v)for k,v in seen.items()}
    if counts!=dict(materials=600,forced=200,smoke=152,volume=20):raise ValueError("identity")
    index=root/"cohort.json"
    write(index,dict(entries=entries,prior_pressure=len(a),prior_drivers=len(b),
                     distinct=counts,sizes=SIZES))
    labels={}
    for name in PLANS:
        x=np.vstack(inp[name])[permutation()]
        if x.shape!=(N,75)or not np.isfinite(x).all()or x.dtype!=np.float32:raise ValueError("input")
        if len(np.unique(x,axis=0))!=N:raise ValueError("non-distinct")
        for tag,v in ((name,x),("pilot",x[:,:16])):
            f=root/"blind"/(tag+".npz")
            npfile(f,x=v)
            digest=sha(f.read_bytes())
            if tag in labels and labels[tag]!=digest:raise ValueError("common pilot")
            labels[tag]=digest
    f=root/"blind"/"manifest.json"
    write(f,dict(n=N,identity=sha(index.read_bytes()),queries=labels))
    print("Registered",N,counts,sha(f.read_bytes()))
if __name__=="__main__":export(*map(Path,sys.argv[1:]))
