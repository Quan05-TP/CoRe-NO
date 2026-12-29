"""Matched exploratory screen. No split or action is selected on an unseen panel."""
from pathlib import Path
import sys,random
import torch
import numpy as np
from . import archive
from .budget import fit,configure,purge,digest
from .schedule import snapshot
from .rim_source import views,shard
from .rim_invert import PANELS,score
from .rim_plan import LAYOUTS
from .rim_reader import build,objective,ARMS
from .span_score import rows

SEEDS=(547217,547223,547241,547253)
SECONDS=50.
STEPS=8192
CLOCKS=("time","fixed")


def inputs(home):
    keys={}
    panels={}
    folder=home/"panels"
    for p in PANELS:
        info=archive.get(folder/(p+".json"))
        v=archive.load(folder/(p+".npz"),info["data"])
        keys[p]=info["data"]
        a,b,c,x=zip(*views(v))
        panels[p]=(v["y"].astype("d"),list(zip(a,b,c)),torch.cat(x).to("cuda"))
    return keys,panels


def source(home):
    arrays=[]
    for i in range(8):
        arrays.append(np.load(shard(home/"source",i),allow_pickle=False))
    return torch.from_numpy(np.concatenate(arrays)).to("cuda")


def order(seed):
    a=list(ARMS)
    random.Random(70897*seed+2).shuffle(a)
    return a


@torch.no_grad()
def evaluate(net,states,panels):
    values=[]
    for clock in CLOCKS:
        net.load_state_dict(states[clock])
        for p,(y,labels,x)in panels.items():
            out=torch.cat([net(w)for w in x.split(768)]).cpu().numpy().astype("d")
            assert np.isfinite(out).all()
            for (g,j,s),pred in zip(labels,out.reshape(len(labels),len(y),16)):
                r=score(y,pred)
                values.append(dict(clock=clock,panel=p,gap=g,layout=LAYOUTS[j],
                                   stride=s,windows=len(y),**r))
    return values


def train(home,slot=None):
    configure()
    torch.cuda.set_per_process_memory_fraction(.39)
    out=home/"fit"
    out.mkdir(exist_ok=True)
    data=source(home)
    sha=digest(data)
    keys,panels=inputs(home)
    print("data",len(data),sha,flush=True)
    opts=dict(lr=.00054,batch=128,factory=build,loss_fn=objective)
    warm=fit("BlendRim",data,631361,limit=7.,steps=128,**opts)
    del warm
    if slot is not None:assert slot in range(8)
    for j,seed in enumerate(SEEDS):
        names=order(seed) if slot is None else [order(seed)[slot]]
        for name in names:
            purge()
            f=out/f"{name}{seed}.json"
            t=f.with_suffix(".pt")
            g=f.with_suffix(".scores")
            if not f.exists():
                net,meta,states=fit(name,data,seed,limit=SECONDS,steps=STEPS,**opts)
                archive.put(f,dict(stats=meta,file=snapshot(t,states),source=sha))
                del net,states
            a=archive.get(f)
            assert a["source"]==sha and archive.stamp(t)==a["file"]
            assert a["stats"]["limit"]==SECONDS and a["stats"]["steps"]==STEPS
            if not g.exists():
                net=build(name).eval().cuda()
                st=torch.load(t,map_location="cpu",weights_only=True)
                results=evaluate(net,st,panels)
                archive.put(g,dict(inputs=keys,fit=archive.stamp(f),rows=results))
                del net,st
            v=archive.get(g)
            assert v["inputs"]==keys and v["fit"]==archive.stamp(f)
            for tick in CLOCKS:
                print(seed,name,tick,*[round(np.mean([r["spatial"] for r in v["rows"]
                    if r["clock"]==tick and r["panel"]==p]),5)for p in PANELS],flush=True)


def export(home,out):
    table=[]
    ledger=[]
    keys={p:archive.stamp(home/"panels"/(p+".npz"))for p in PANELS}
    sha=digest(source(home).cpu())
    for seed in SEEDS:
        draws=set()
        for name in order(seed):
            f=home/"fit"/f"{name}{seed}.json"
            t=f.with_suffix(".pt")
            g=f.with_suffix(".scores")
            a,v=archive.get(f),archive.get(g)
            assert a["source"]==sha and a["file"]==archive.stamp(t)
            assert v["inputs"]==keys and v["fit"]==archive.stamp(f)
            q=a["stats"]
            assert (q["seed"],q["model"],q["limit"],q["steps"],q["lr"],q["batch"])==(
                    seed,name,SECONDS,STEPS,.00054,128)
            assert q["used"]["time"][1]<=SECONDS and q["used"]["fixed"][0]==STEPS
            draws.add(q["draw"])
            assert len(draws)==1
            ledger.append(dict(arm=name,seed=seed,fit=v["fit"],file=a["file"],draw=q["draw"],
                         params=q["parameters"],scores=archive.stamp(g),used=q["used"]))
            idx=set()
            for r in v["rows"]:
                key=tuple(r[k]for k in ("clock","panel","gap","layout","stride"))
                assert key not in idx
                idx.add(key)
                table.append(dict(seed=seed,reader=name,**r))
            assert len(idx)==2*4*3*8*2
    out.mkdir(exist_ok=True,parents=True)
    rows(out/"learned.csv",table)
    archive.put(out/"learned.json",dict(exploratory=True,source=sha,panels=keys,runs=ledger))


if __name__=="__main__":
    {"train":train,"export":export}[sys.argv[1]](*map(Path,sys.argv[2:]))
