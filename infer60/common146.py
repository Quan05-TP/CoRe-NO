"""Input-only checks and cache common to every H146 reader.

No H140 response files are accessible through this module's work list.
"""
from pathlib import Path
import time,sys,hashlib
import numpy as np
import torch
from . import batch141 as b
from .registry import ar,save,table

ROOT="common146a"
BATCH=96


def plans():
    for p in b.PARTS:
        for g in b.GAPS:
            yield p,g


def shards(home):
    f=home/"release140a"/"inventory.json"
    assert ar.stamp(f)==b.NEW
    book=ar.get(f)
    for p,g in plans():
        for a in range(0,book[p]["n"],BATCH):
            yield p,g,a,min(book[p]["n"],a+BATCH)


def piece(root,p,g,a):
    return root/f"{p}_{g}_{a}.npz"


def build(home,root,slot,n):
    for p,g,a,e in list(shards(home))[slot::n]:
        f=piece(root,p,g,a)
        if f.with_suffix(".json").exists():
            assert ar.get(f.with_suffix(".json"))["sha"]==ar.stamp(f)
            continue
        h,q=b.observed(home,p,g,"cpu")
        start=time.perf_counter()
        res=b.old.c.linear(h[a:e],q[a:e],g)
        sec=time.perf_counter()-start
        assert res["legacy"].shape==(e-a,20+q.size(1),len(b.c.BASIC),16)
        level=res["level"][...,b.old.c.LEVEL]
        assert level.shape==q[a:e].shape[:2]
        sha=save(f,traces=res["legacy"].numpy(),level=level.numpy())
        ar.put(f.with_suffix(".json"),dict(panel=p,gap=g,start=a,end=e,seconds=sec,sha=sha,obs=b.NEW))
        print("done",p,g,a,e,round(sec,2),flush=True)
    print("end",slot,flush=True)


def common(home,p,g,device):
    out=[]
    for name,gap,a,e in shards(home):
        if (p,g)!=(name,gap):continue
        f=piece(home/ROOT,p,g,a)
        d=ar.get(f.with_suffix(".json"))
        assert (d["panel"],d["gap"],d["start"],d["end"],d["obs"])==(p,g,a,e,b.NEW)
        out.append(ar.load(f,d["sha"]))
    return tuple(torch.as_tensor(np.concatenate([r[k]for r in out]),device=device)
                 for k in ("traces","level"))


def earlier(home):
    for p,g,h,q,_ in b.old_rows(home,"cpu"):
        yield "dev",p,g,h.numpy(),q.numpy()
    for code,key in ((80,b.old.d.PUBLIC),(110,b.old.spec.INV)):
        root=home/f"release{code}a"
        f=root/"inventory.json"
        assert ar.stamp(f)==key
        for p,book in ar.get(f).items():
            for g in b.GAPS:
                d=ar.load(root/"instrument"/f"{p}{g}.npz",book["instrument"][str(g)])
                yield str(code),p,g,d["h"],d["q"]


def digest(row):
    x=np.ascontiguousarray(row,dtype="<f4")
    assert np.isfinite(x).all()
    return hashlib.sha256(x.tobytes()).digest()


def signature(h,q):
    assert len(h)==len(q)and h.shape[1:]==(4060,)and q.shape[2:]==(75,)
    A=[digest(x)for x in h]
    B=[digest(x)for x in q.reshape(-1,75)]
    C=[x+y for x,vs in zip(A,q)for y in map(digest,vs)]
    return [set(z)for z in (A,B,C)]


def audit(home,root):
    keys=("history","request","packet")
    tests={(p,g):signature(*(x.numpy()for x in b.observed(home,p,g,"cpu")))for p,g in plans()}
    rows=[]
    def compare(name,a,r,g,h,q,sets):
        d=dict(stage=name,earlier=a,study=r,gap=g,n=len(h),t=q.shape[1])
        for k,x,y in zip(keys,sets,tests[r,g]):
            d[k+"_equal"]=len(x&y)
            d[k+"_reference"]=len(x)
            d[k+"_new"]=len(y)
        rows.append(d)
    for name,a,g,h,q in earlier(home):
        sets=signature(h,q)
        for p in b.PARTS:
            compare(name,a,p,g,h,q,sets)
    for j,(p,g)in enumerate(plans()):
        h,q=b.observed(home,p,g,"cpu")
        for a in b.PARTS[:b.PARTS.index(p)]:
            compare("new",p,a,g,h,q,tests[p,g])
    assert len(rows)==(12+6+5)*2*4+12
    for k in keys:print(k,sum(r[k+"_equal"]for r in rows))
    table(root/"overlap.csv",rows)
    print("comparisons",len(rows),flush=True)


if __name__=="__main__":
    tag,path,*args=sys.argv[1:]
    torch.set_num_threads(1)
    if not args:audit(Path(path),Path(tag))
    else:build(Path(path),Path(tag),*map(int,args))
