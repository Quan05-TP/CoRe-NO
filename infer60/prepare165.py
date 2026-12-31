"""Derive exterior-only histories. No model or score is run at this stage."""
from pathlib import Path
import itertools,sys,time
import numpy as np
from . import fetch165 as f,bases154 as old,prepare80 as core,common146 as c
from .registry import ar,save,table
from .report69 import archive

ROOT="release165a"
TICKS=tuple(range(28,51,8))
GAPS=(14,4)


def extract(home,root,p,v):
    t=time.monotonic()
    file=f.file(home,p)
    assert file.stat().st_size==v["size"]and ar.stamp(file)==v["sha"]
    x=np.load(file,allow_pickle=False,mmap_mode="r")
    assert x.shape==(100,51,1+(p in ("Viscous","Gray")),128,128)
    assert x.dtype==np.float32
    records=[]
    stack={g:[]for g in GAPS}
    for j,block in enumerate(x):
        scalar=block[:,0]
        assert np.isfinite(scalar[:51]).all()
        records.append(dict(run=j,cluster=j,initial=c.digest(scalar[0]).hex(),ticks=TICKS))
        for g in GAPS:stack[g].append(core.extract(scalar,g,64,64)[:3])
    m={}
    for g in GAPS:
        h,q,y=map(np.stack,zip(*stack[g]))
        assert h.shape==(100,4060)and q.shape==(100,3,75)and y.shape==(100,3,16)
        assert np.isfinite(y).all() and h.dtype==q.dtype==np.float32 and y.dtype==np.float64
        obs=save(root/"instrument"/f"{p}{g}.npz",h=h,q=q)
        ans=save(root/"answer"/f"{p}{g}.npz",z=y)
        m[str(g)]=dict(instrument=obs,answer=ans)
    path=root/"metadata"/(p+".json")
    ar.put(path,dict(study=p,source=v,meta=m,runs=records))
    print("extracted",p,len(records),round(time.monotonic()-t,2),flush=True)


def overlap(home,root):
    inv={}
    initial={}
    seen={}
    tests=[]
    census=[]
    for p,i,v in f.jobs(home):
        path=root/"metadata"/(p+".json")
        meta=ar.get(path)
        assert meta["study"]==p and meta["source"]==v and len(meta["runs"])==100
        initial[p]=[k["initial"]for k in meta["runs"]]
        inv[p]=dict(record=ar.stamp(path),n=100,t=3,instrument={k:d["instrument"]for k,d in meta["meta"].items()})
        for g in GAPS:
            file=root/"instrument"/f"{p}{g}.npz"
            z=ar.load(file,inv[p]["instrument"][str(g)])
            assert ar.stamp(root/"answer"/f"{p}{g}.npz")==meta["meta"][str(g)]["answer"]
            h,q=z["h"],z["q"]
            s=c.signature(h,q)
            seen[p,g]=s
            census.append(dict(study=p,gap=g,records=len(h),times=q.shape[1],ic=len(set(initial[p])),
                          histories=len(s[0]),requests=len(s[1]),combined=len(s[2])))
    def compare(label,a,g,x,p):
        vals=[len(u&v)for u,v in zip(x,seen[p,g])]
        tests.append(dict(source=label,old=a,new=p,gap=g,history=vals[0],query=vals[1],combined=vals[2]))
    for label,a,g,h,q in c.earlier(home):
        x=c.signature(h,q)
        for p in f.LABELS:compare(label,a,g,x,p)
    for a,g in c.plans():
        x=c.signature(*(u.numpy()for u in c.b.observed(home,a,g,"cpu")))
        for p in f.LABELS:compare("140",a,g,x,p)
    for a,g in old.plans():
        x=c.signature(*(u.numpy()for u in old.get(home,a,g,"cpu")))
        for p in f.LABELS:compare("153",a,g,x,p)
    first=[]
    for a in old.PARTS:
        js=home/old.INPUT/"metadata"/(a+".json")
        assert ar.stamp(js)==ar.get(home/old.INPUT/"inventory.json")[a]["record"]
        u=set(item["initial"]for item in ar.get(js)["runs"])
        for p in f.LABELS:first.append(dict(old=a,new=p,shared=len(u.intersection(initial[p]))))
    table(root/"starts.csv",first)
    print("prior starts",sum(v["shared"]for v in first),flush=True)
    links=[]
    for p,q in itertools.combinations(f.LABELS,2):
        x,y=initial[p],initial[q]
        links.append(dict(left=p,right=q,shared=len(set(x)&set(y)),same_index=sum(a==b for a,b in zip(x,y))))
        for g in GAPS:compare("165",p,g,seen[p,g],q)
    assert len(tests)==(12+6+5+4+8)*16+56
    for row in links:
        if row["shared"]:print(row,flush=True)
    print("overlap",len(tests),*[sum(x[k] for x in tests)for k in ("history","query","combined")])
    for row in census:
        if min(row["ic"],row["histories"])!=100 or row["combined"]!=300:print(row)
    for k,v in (("initial",links),("overlap",tests),("census",census)):table(root/(k+".csv"),v)
    ar.put(root/"inventory.json",inv)
    print("inventory",ar.stamp(root/"inventory.json"),flush=True)
    archive(home,root,["starts.csv","census.csv","initial.csv","overlap.csv","inventory.json"],"pack165_")


if __name__=="__main__":
    name,path=sys.argv[1:]
    assert name==ROOT
    home,root=Path(path),Path(name)
    for k in ("instrument","answer","metadata"):(root/k).mkdir(exist_ok=True)
    for p,i,v in f.jobs(home):
        if not (root/"metadata"/(p+".json")).exists():extract(home,root,p,v)
    overlap(home,root)
