"""Release 1. Accept only pilot arrays, IDs of fitted parameters and layouts."""
import sys,time
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from reach53.aperture import COMMON,design
from reach53.aperture_linear import law,decide as variance
from reach53.horizon_orders import rule_names
from reach53.budget import configure,clock
from .decision import decide
from .train_policy import policies
from .registry import (ORD,ACQ,TICKS,CHOICES,ORDERS,READERS,SLOTS,NEURAL,METHODS,PRIMARY,
                       GAPS,PANELS,valid,checked,thefile,allfits,table,ar,gaps,N,SEEDS,OBS)


def initial(x,g):
    assert x.shape==(len(x),COMMON) and np.isfinite(x).all()
    return np.column_stack([x,np.full(len(x),GAPS.index(g)),np.ones(len(x))]).astype("f")


@lru_cache(maxsize=3)
def geometry(g):
    plans=design(g)
    return law(plans[0,:COMMON]),list(map(law,plans))


def pilot(home,p,reg):
    data=ar.load(thefile(home/"pilot60a",p),reg[p]["pilot"])
    assert set(data)=={"x"}
    raw=data["x"]
    assert raw.shape==(len(gaps(p)),reg[p]["windows"],COMMON)
    return raw


def posterior(x,g):
    q=variance(x,*geometry(g))
    assert tuple(q)==rule_names()
    return np.stack(list(q.values()),1)


def run(home,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    reg=valid(home,key)
    stamps=allfits(home,slot)
    dest=home/ORD
    xs={}
    controls={}
    for p in PANELS:
        raw=pilot(home,p,reg)
        xs[p]=torch.tensor(np.stack([initial(x,g)for x,g in zip(raw,gaps(p))]),device="cuda")
        controls[p]=np.stack([posterior(x,g)for x,g in zip(raw,gaps(p))])
    for tick in TICKS:
        models,default=policies(home/ACQ,slot,tick)
        files={}
        start=clock("cuda")
        for p in PANELS:
            x=xs[p]
            g,n,d=x.shape
            assert d==COMMON+2
            values,stats=decide(models,x.reshape(-1,d),default)
            picks=values.cpu().numpy().reshape(g,n,len(ORDERS))
            choice=np.concatenate([picks,controls[p]],2).astype("u1")
            assert choice.shape==(g,n,len(CHOICES)) and choice.max()<N
            path=thefile(dest/tick/str(slot),p)
            files[p]=ar.pack(path,choice=choice,foresee=stats.cpu().numpy().reshape(g,n,2,N))
        elapsed=clock("cuda")-start
        info=dest/tick/str(slot)/"orders.json"
        doc=dict(split=key,slot=slot,tick=tick,files=files,
                 weights=[z["sha"]for z in stamps if z["reader_tick"]==tick])
        if not info.exists():ar.put(info,dict(doc,seconds=elapsed))
        check=ar.get(info)
        assert all(check[k]==v for k,v in doc.items())
        print("order",slot,tick,elapsed,flush=True)
    print("end",slot,flush=True)


def lock(home,key):
    reg=valid(home,key)
    dest=home/ORD
    schedule={}
    stages=[]
    weight={}
    for slot in SLOTS:
        rec=allfits(home,slot)
        weight[str(slot)]={row["method"]:row["sha"]for row in rec if row["stage"]=="read"}
        stages.extend(rec)
        for tick in TICKS:
            folder=dest/tick/str(slot)
            info=ar.get(folder/"orders.json")
            assert (info["split"],info["slot"],info["tick"])==(key,slot,tick)
            assert info["weights"]==[r["sha"]for r in rec if r["reader_tick"]==tick]
            for p in PANELS:
                orders=ar.load(thefile(folder,p),info["files"][p])
                z=orders["choice"]
                assert z.shape==(len(gaps(p)),reg[p]["windows"],len(CHOICES))
                assert z.max()<N and z.dtype==np.uint8
                assert np.all(z[:,:,len(METHODS):len(METHODS)+N]==np.arange(N))
            schedule[f"{tick}{slot}"]=info
    assert len(stages)==len(SLOTS)*(len(NEURAL)+len(TICKS)*len(METHODS))
    table(dest/"budget.csv",stages)
    file=dest/"locked.json"
    ar.put(file,dict(split=key,choices=CHOICES,readers=READERS,weights=weight,
                     schedule=schedule,budget=ar.stamp(dest/"budget.csv"),seeds=SEEDS))
    print("locked",ar.stamp(file),"training",len(stages),flush=True)


def decision(home,rec,tick,slot,p):
    key=rec["schedule"][f"{tick}{slot}"]["files"][p]
    return ar.load(thefile(home/ORD/tick/str(slot),p),key)


if __name__=="__main__":
    job,slot,root,key=sys.argv[1:]
    if job=="lock":lock(Path(root),key)
    else:
        assert job==ORD
        run(Path(root),int(slot),key)
