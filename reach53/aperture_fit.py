"""Eight paired A800 lanes, each training every architecture on one common draw."""
import random
import sys
from pathlib import Path
import numpy as np
import torch
from . import archive
from .aperture import GAPS,N,NAMES,available,start,finish,make_packet
from .aperture_reader import ARMS,Chord,objective
from .aperture_source import materialize,WIDTH
from .budget import configure,fit,purge,digest
from .schedule import snapshot
from .evaluate import await_fit
from .rim_gpu import wait
from .rim_invert import PANELS,score
from .span_score import rows

SEEDS=(591073,591079,591089,591097,591107,591127,591131,591137)
STEPS=8192
SECONDS=50.
CLOCKS=("time","fixed")


def names(slot):
    # Balanced positions to control drift throughout the run.
    a=list(ARMS)
    random.Random(765231).shuffle(a)
    return a[slot:]+a[:slot]


def bank(folder,stage,device="cuda"):
    arrays=[]
    for i in range(8):
        f=folder/f"data{stage}_{i}.npy"
        m=archive.get(f.with_suffix(".json"))
        assert m["sha"]==archive.stamp(f)and m["rows"]==49152
        assert (m["stage"],m["slot"],m["blocks"])==(stage,i,8)
        arrays.append(np.load(f,allow_pickle=False))
    u=torch.from_numpy(np.concatenate(arrays)).to(device)
    assert u.shape==(393216,WIDTH)
    return u


def fixed_actions(data,seed):
    # Each simulated trajectory contributes only one purchase to training.
    g=torch.Generator(device=data.device).manual_seed(10007*seed)
    order=torch.randint(N,(len(data),1),device=data.device,generator=g)
    return torch.cat((data,order.to(data.dtype)),1)


def panel_inputs(root):
    ids={}
    panels={}
    for panel in PANELS:
        f=root/(panel+".npz")
        key=archive.get(f.with_suffix(".json"))["data"]
        t=archive.load(f,key)
        v=available(t["x"])
        packs=[]
        for gap in GAPS:
            pilot=start(v,gap)
            for a in range(N):
                obs=finish(v,gap,np.full(len(v),a),pilot)
                packs.append(make_packet(obs,a,gap,t["dt"]))
        ids[panel]=key
        panels[panel]=torch.from_numpy(np.concatenate(packs)).cuda(),t
    return ids,panels


@torch.no_grad()
def score_dev(net,states,panels):
    table=[]
    for tick in CLOCKS:
        net.load_state_dict(states[tick])
        for panel,(x,t)in panels.items():
            y=t["y"].astype("d")
            p=torch.cat([net(b)for b in x.split(512)]).cpu().numpy().astype("d")
            assert np.isfinite(p).all()
            pred=p.reshape(len(GAPS),N,len(y),16)
            for g,gap in enumerate(GAPS):
                for a,name in enumerate(NAMES):
                    table.append(dict(clock=tick,panel=panel,gap=gap,purchase=name,
                                 windows=len(y),**score(y,pred[g,a])))
    return table


def fit_reader(root,slot):
    out=root/"fit"
    out.mkdir(exist_ok=True)
    seed=SEEDS[slot]
    ids,panels=panel_inputs(root/"panels")
    raw=bank(root/"source",0)
    key=digest(raw)
    data=fixed_actions(raw,seed)
    plan=digest(data[:,-1])
    del raw
    args=dict(factory=Chord,loss_fn=objective,lr=.00054,batch=128)
    # Force the geometry cache and optimizer paths to initialize before timing.
    fit("Chord",data,59417,limit=4.,steps=128,**args)
    draw=None
    for name in names(slot):
        f=out/f"{name}_{slot}.json"
        t=f.with_suffix(".pt")
        g=f.with_suffix(".scores")
        purge()
        if not f.exists():
            model,stats,states=fit(name,data,seed,limit=SECONDS,steps=STEPS,**args)
            archive.put(f,dict(source=key,actions=plan,stats=stats,file=snapshot(t,states)))
            del model,states
        r=archive.get(f)
        assert (r["source"],r["actions"],r["file"])==(key,plan,archive.stamp(t))
        m=r["stats"]
        assert (m["seed"],m["model"],m["steps"],m["limit"])==(seed,name,STEPS,SECONDS)
        if draw is None:draw=m["draw"]
        assert m["draw"]==draw
        if not g.exists():
            net=Chord(name).eval().cuda()
            st=torch.load(t,map_location="cpu",weights_only=True)
            report=score_dev(net,st,panels)
            archive.put(g,dict(fit=archive.stamp(f),panels=ids,rows=report))
            del net,st
        a=archive.get(g)
        assert a["panels"]==ids and a["fit"]==archive.stamp(f)
        print("reader",slot,name,m["used"],flush=True)


def run(root,slot,prior):
    configure()
    assert slot in range(8)and len(ARMS)==len(SEEDS)==8
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(prior/f"lane{slot}.log",slot,timeout=54000)
    torch.cuda.set_per_process_memory_fraction(.45)
    for stage in (0,1):
        f=materialize(root/"source",slot,stage)
        print("bank",slot,stage,archive.stamp(f),flush=True)
    wait([root/"source"/f"data0_{k}.json"for k in range(8)],27000)
    fit_reader(root,slot)
    print("end",slot,flush=True)


def report(root,out):
    table=[]
    ledger=[]
    keys={p:archive.stamp(root/"panels"/(p+".npz"))for p in PANELS}
    src=digest(bank(root/"source",0,"cpu"))
    for slot,seed in enumerate(SEEDS):
        await_fit(root/f"lane{slot}.log",slot,timeout=54000)
        draws=set()
        for name in names(slot):
            f=root/"fit"/f"{name}_{slot}.json"
            g=f.with_suffix(".scores")
            a,v=archive.get(f),archive.get(g)
            assert a["source"]==src and a["file"]==archive.stamp(f.with_suffix(".pt"))
            assert v["fit"]==archive.stamp(f)and v["panels"]==keys
            u=a["stats"]
            assert (u["model"],u["seed"],u["lr"],u["limit"],u["steps"],u["batch"])==(
                     name,seed,.00054,SECONDS,STEPS,128)
            assert u["used"]["time"][1]<=SECONDS and u["used"]["fixed"][0]==STEPS
            draws.add((u["draw"],a["actions"]))
            assert len(draws)==1
            ledger.append(dict(reader=name,slot=slot,seed=seed,fit=v["fit"],file=a["file"],
                     actions=a["actions"],draw=u["draw"],params=u["parameters"],used=u["used"],
                     scores=archive.stamp(g)))
            seen=set()
            for r in v["rows"]:
                key=tuple(r[k]for k in ("clock","panel","gap","purchase"))
                assert key not in seen
                seen.add(key)
                table.append(dict(reader=name,seed=seed,**r))
            assert len(seen)==2*len(keys)*len(GAPS)*N
    assert len(ledger)==64
    out.mkdir(exist_ok=True,parents=True)
    rows(out/"readers.csv",table)
    archive.put(out/"readers.json",dict(scope="development",runs=ledger,panels=keys,source=src))
    print("checked",len(ledger),len(table),flush=True)


if __name__=="__main__":
    if sys.argv[2]=="report":report(Path(sys.argv[1]),Path(sys.argv[3]))
    else:run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
