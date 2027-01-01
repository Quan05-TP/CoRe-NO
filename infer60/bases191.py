"""H191. Same observation-only workflow for independent trajectories."""
from pathlib import Path
import torch,sys,numpy as np,time
from . import bases154 as original,fore149 as f,prepare188 as data,short170 as short
from .design80 import ctr
from .registry import ar,table,save

ROOT="bases191a"
INPUT="release188n"
KEY="49e5ae86944bb050cf6d396f7bf0eb5333ce4547264302adb748862ab57c1e54"
PARTS=tuple('3_'+k for k in data.NATIVE)
GAPS=(14,)
CHAINS=original.CHAINS
b=original.b


def plans():
    for g in GAPS:
        for p in PARTS:yield p,g


def get(home,p,g,device="cuda"):
    path=home/INPUT/"inventory.json"
    assert ar.stamp(path)==KEY and p in PARTS and g in GAPS
    x=ar.load(path.parent/"instrument"/f"{p}.npz",ar.get(path)[p]["history"])
    assert set(x)=={"h","q"}and x["h"].shape==(256,4060)and x["q"].shape==(256,2,75)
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
    assert (i<4)==(kind=="spectral")
    for p,g in list(plans())[i%4::4]:
        name=file(root,p,g,kind)
        if name.with_suffix(".json").exists():
            read(home,p,g,kind)
            continue
        h,q=get(home,p,g,device)
        assert short.verify(h,g)
        assert data.layout(data.NATIVE[p[2:]][1])[0].shape==(4060,3)
        tic=lambda:time.perf_counter()if kind=="classic"else b.clock("cuda")
        t=tic()
        if kind=="classic":
            res=b.old.c.linear(h,q,g)
            end=tic()
            traces=res["legacy"]
            level=res["level"][...,b.old.c.LEVEL]
            assert traces.shape==(256,22,len(b.c.BASIC),16)and level.shape==q.shape[:2]
            arrays=dict(traces=traces.numpy(),level=level.numpy())
        else:
            bank=ctr(b.kr.packet(h,q,g)[0].double())
            nested=f.t.strict_bank(h,g)
            end=tic()
            assert bank.shape==(256,22,30,16)and nested.shape==(256,4,20,30,16)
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
