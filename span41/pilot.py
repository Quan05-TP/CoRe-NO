"""Exploratory fits on released panels and one numerical control only."""
import csv,json,time
from pathlib import Path
import numpy as np
import torch
from aperture32 import data
from relay35 import study
from escape30 import budget
from pulse38 import pilot, stream
from . import checks

SEED=412243
BASE=("March","Cross","Transport","Chart","Cone","Window")
KEYS=("H36Room","H36Mesh","Check10000","Check100000","Check1000000",
      "H31Devito","H31Mantle1","H31Mantle2","H36Smoke","H36Tracer","H36Buoyancy")
measure=pilot.measure


def create(name,bank):
    if name.startswith("Order"):
        from . import order
        return order.create(name,bank)
    if name.startswith("Axis"):
        from . import axes
        return axes.create(name,bank)
    if name.startswith("Span"):
        from . import packet
        return packet.create(name,bank)
    if name.startswith("RelayX"):
        from . import reader
        return reader.create(name,bank)
    return pilot.create(name,bank)


def fit(name,bank,seed,steps=8192,batch=32,limit=34.,lr=.00041,quantum=256):
    loss=[]
    def make():
        net,fn=create(name,bank)
        loss.append(fn)
        return net
    def objective(p,y,q,net):
        return loss[0](p,y,q,net)
    return budget.fit(make,objective,bank,seed,fixed=steps,limit=limit,
                    lr=lr,batch=batch,quantum=quantum,maximum=steps*10)


@torch.no_grad()
def report(net,states,example,meta,name,seed,dest,save):
    x,y,k=example
    net.eval()
    core=data.I.CORE
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    y=y[:,core].astype(float)
    preds={}
    rows=[]
    for b in ("fixed","time"):
        net.load_state_dict(states[b],strict=True)
        ans=study.S.read(net,x)[:,core]
        assert np.isfinite(ans).all()
        pr=ans.astype(float)
        if save:preds[b]=ans
        for panel in dict.fromkeys(k):
            mask=k==panel
            rows.append(dict(model=name,budget=b,seed=seed,panel=panel,steps=meta["used"][b][0],
                           seconds=meta["used"][b][1],**measure(y[mask],pr[mask],panel)))
        means=[round(np.mean([r["skill"]for r in rows if r["budget"]==b and
                             r["panel"]==prefix]),2) for prefix in KEYS]
        print(name,b,*means,flush=True)
    path=dest/(name+"_"+str(seed))
    if save:np.savez(path.with_suffix(".npz"),**preds)
    path.with_suffix(".json").write_text(json.dumps(meta,indent=1)+"\n")
    with path.with_suffix(".csv").open("w",newline="")as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(args,work,inputs,models=BASE,seed=SEED,folder="screen",save=True,modify=None,saveweights=False,**opts):
    study.training()
    dest=work/folder
    dest.mkdir(exist_ok=True)
    print("panels",*KEYS,flush=True)
    example,_=checks.data_for_tests(*inputs)
    print("checks",len(example[0]),flush=True)
    bank=stream.train(args)
    torch.cuda.empty_cache()
    if modify:bank=modify(bank,work)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print("bank",list(map(len,bank)),torch.cuda.mem_get_info(),flush=True)
    pins=set()
    for name in models:
        path=dest/(name+"_"+str(seed))
        if path.with_suffix(".csv").exists():
            pins.add(json.loads(path.with_suffix(".json").read_bytes())["draw"])
            continue
        study.training()
        print("start",name,seed,flush=True)
        torch.cuda.reset_peak_memory_stats()
        net,meta,states=fit(name,bank,seed,**opts)
        pins.add(meta["draw"])
        assert len(pins)==1
        meta.update(gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),
                    model=name,training=list(map(len,bank)))
        report(net,states,example,meta,name,seed,dest,save)
        if saveweights:
            torch.save(states,path.with_suffix(".pt"))
        del net,states
        torch.cuda.empty_cache()
    assert len(pins)==1
