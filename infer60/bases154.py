"""Observation-only services for the APEBench-derived data."""
from pathlib import Path
import sys,torch,numpy as np,time
from . import fetch153 as data,fore149 as f,common146 as c
from .registry import ar,save,table
from .design80 import ctr,rms

ROOT="bases154a"
INPUT="release153a"
KEY="0c768f57fcad2a622491effcd33444ba4ce99f93bf2ea25e65f536d6cb26f8b8"
PARTS=data.LABELS
GAPS=(14,4)
CHAINS=("time","fixed")
b=f.b


def plans():
    for g in GAPS:
        for p in PARTS:yield p,g


def get(home,p,g,device="cuda"):
    path=home/INPUT/"inventory.json"
    assert ar.stamp(path)==KEY and p in PARTS and g in GAPS
    x=ar.load(path.parent/"instrument"/f"{p}{g}.npz",ar.get(path)[p]["instrument"][str(g)])
    assert set(x)=={"h","q"}and x["h"].shape==(30,4060)and x["q"].shape==(30,10,75)
    return tuple(torch.as_tensor(x[k],device=device)for k in ("h","q"))


def file(root,p,g,kind):return root/f"{p}_{g}_{kind}.npz"


def read(home,p,g,kind):
    name=file(home/ROOT,p,g,kind)
    meta=ar.get(name.with_suffix(".json"))
    assert (meta["key"],meta["panel"],meta["gap"],meta["kind"])==(KEY,p,g,kind)
    return ar.load(name,meta["sha"])


@torch.no_grad()
def compute(root,home,i,kind):
    assert kind in ("classic","spectral")
    device="cpu" if kind=="classic"else"cuda"
    if kind=="spectral":b.timecheck()
    for p,g in list(plans())[i::8]:
        name=file(root,p,g,kind)
        if name.with_suffix(".json").exists():
            read(home,p,g,kind)
            continue
        h,q=get(home,p,g,device)
        tic=lambda:time.perf_counter()if kind=="classic"else b.clock("cuda")
        t=tic()
        if kind=="classic":
            res=b.old.c.linear(h,q,g)
            end=tic()
            traces=res["legacy"]
            level=res["level"][...,b.old.c.LEVEL]
            assert traces.shape==(30,30,len(b.c.BASIC),16)and level.shape==q.shape[:2]
            arrays=dict(traces=traces.numpy(),level=level.numpy())
        else:
            bank=ctr(b.kr.packet(h,q,g)[0].double())
            nested=f.t.strict_bank(h,g)
            end=tic()
            assert bank.shape==(30,30,30,16)and nested.shape==(30,4,20,30,16)
            arrays=dict(bank=bank.cpu().numpy(),nested=nested.cpu().numpy())
        assert all(np.isfinite(v).all()for v in arrays.values())
        digest=save(name,**arrays)
        ar.put(name.with_suffix(".json"),dict(key=KEY,panel=p,gap=g,slot=i,kind=kind,sha=digest,seconds=end-t))
        print("cached",p,g,kind,round(end-t,2),flush=True)
    print("end",i,kind,flush=True)


def gather(home,p,g):
    h,q=get(home,p,g)
    classic=read(home,p,g,"classic")
    spec=read(home,p,g,"spectral")
    return (h,q,*(torch.as_tensor(a,device="cuda")for a in (classic["traces"],classic["level"],spec["bank"],spec["nested"])))


if __name__=="__main__":
    name,path,slot,kind=sys.argv[1:]
    assert name==ROOT
    torch.set_num_threads(1)
    compute(Path(name),Path(path),int(slot),kind)
