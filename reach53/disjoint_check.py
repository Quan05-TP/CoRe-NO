"""Development only. Reuse released Frontier with Even and check source transfer."""
from pathlib import Path
import sys
import numpy as np
import torch
from . import archive as ar
from .budget import configure,purge,clock,digest,fit
from .aperture_fit import CLOCKS
from .aperture import GAPS
from .disjoint import ARMS,Support,pack,loss,centered,slopes,rms,projection,basis
from .disjoint_fit import LEAD,SEEDS,STEPS,LIMIT,LR,prepare,factory
from .disjoint_source import bank, KINDS, COPIES, SAMPLES, BLOCKS, ROWS
from .evaluate import await_fit
from .frontier_data import PANELS
from .frontier_forecast import DESIGN
from .frontier_train import restore
from .frontier_fit import balanced
from .horizon_forecast import inputs,packet
from .horizon_reduce import raw
from .horizon_report import table,mean,grouped
from .schedule import validate_record,snapshot
from .span_score import rows


CANDIDATES=("SelfScale","PlainHead")
TIME=12.
UPDATES=8192
SPLIT="8a9b2f31b32bfa80c6075281d5686c7300b472fd2c41fcf3eaa2e3e073440dae"


def released(root,action=0):
    f=root/"split54a"/"manifest.json"
    assert ar.stamp(f)==SPLIT
    m=ar.get(f)
    test=[]
    for p in PANELS:
        pilot,extras,key=inputs(root/"pilot54a",root/"extra54a",p,DESIGN)
        meta=m["panels"][p]
        assert key==meta["extra"]
        sol=ar.load(root/"answer54a"/(p+".npz"),meta["answer"])
        for i,g in enumerate(GAPS):
            x=packet(pilot[i],extras[i,:,action],i,action)
            test.append((p,g,torch.from_numpy(np.concatenate((x,sol["y"]),1).astype("f")).cuda()))
    return test


def validation(src,seed):
    data=prepare(bank(src,3),seed+61)
    parts=data.reshape(8,BLOCKS//len(KINDS),len(KINDS),3,SAMPLES*COPIES,93)
    return [(p,g,parts[:,:,i,j].reshape(-1,93))for i,p in enumerate(KINDS)
            for j,g in enumerate(GAPS)]


def load(root,name,slot,tick):
    f=root/f"{name}_{slot}.json"
    m=ar.get(f)
    assert ar.stamp(f.with_suffix(".pt"))==m["file"]
    validate_record(m,name,SEEDS[slot],LR,LIMIT,STEPS)
    return restore(factory(name),f,tick),m


def measure(y,q):
    p=centered(q)
    t=centered(y)
    u=raw(y).mean(0)
    e=raw(y-q).mean(0)
    rel=e/u
    d=slopes(y,q,torch.zeros(1,device=q.device)).mean()
    v=basis(y.device).double()
    r1,r2=p@v,t@v
    cos=((r1*r2).sum()/(r1.norm()*r2.norm()).clamp_min(1.e-22))
    return torch.stack([rel[0],rel[1],d,cos,(p.abs().amax(1)<1.e-15).double().mean()])


@torch.no_grad()
def assess(data,net,heads,device="cuda"):
    tags=["Original"]+list(heads)
    values=[]
    index=[]
    for name,gap,array in data:
        results=[]
        for row in array.split(1024):
            p=row[:,:77]
            if not heads:z=net(p)[:,None,:]
            else:
                f,b,dc,unit=pack(p,net)
                parts=[b]+[m(f,b)for m in heads.values()]
                z=(dc[:,None]+torch.stack(parts,1))*unit[:,None]
            results.append(z)
        pred=torch.cat(results).double()
        target=array[:,77:].double()
        for k,q in zip(tags,pred.unbind(1)):
            values.append(measure(target,q))
            index.append(dict(panel=name,gap=gap,n=len(array),adjust=k))
    all_values=torch.stack(values).cpu().numpy()
    assert np.isfinite(all_values).all()and len(index)==len(all_values)
    fields=("spatial","full","slope","cosine","empty")
    return [dict(**i,**dict(zip(fields,v))) for i,v in zip(index,all_values)]


def heads(home,slot,name,tick,cal,net,m,warmup=2.):
    where=home/tick/name/str(slot)
    where.mkdir(parents=True,exist_ok=True)
    seed=728140+slot*123
    t=clock("cuda")
    trial=torch.cat([pack(a[:,:77],net,a[:,77:])for a in cal.split(1024)])
    assert torch.isfinite(trial).all()
    prep=clock("cuda")-t
    key=digest(trial)
    assert m["source"]!=digest(cal)
    print("prepared",name,tick,prep,key,flush=True)
    params=dict(factory=Support,loss_fn=loss,lr=LR)
    if warmup is None:
        # This pass does not contribute weights, gradients, steps or wall time
        # to any scored arm. A slow graph initialization cannot invalidate it.
        from .warmup import prime
        prime(ARMS[0],trial,92314,**params)
    else:fit(ARMS[0],trial,92314,limit=warmup,steps=128,**params)
    result={}
    draw=None
    for kind in balanced(ARMS,slot):
        purge()
        f=where/(kind+".json")
        if not f.exists():
            _,s,states=fit(kind,trial,seed,limit=TIME,steps=UPDATES,**params)
            ar.put(f,dict(slot=slot,trial=key,proposer=m["file"],prep=prep,
                          file=snapshot(f.with_suffix(".pt"),states),stats=s))
            del states,_
        info=ar.get(f)
        validate_record(info,kind,seed,LR,TIME,UPDATES)
        assert info["trial"]==key and info["file"]==ar.stamp(f.with_suffix(".pt"))
        assert info["proposer"]==m["file"]
        if draw is None:draw=info["stats"]["draw"]
        assert draw==info["stats"]["draw"]
        result[kind]=restore(Support(kind),f,tick)
    return result


def run(home,slot,root):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    prior=root/"lead55a"
    src=root/"src55a"
    await_fit(prior/f"lane{slot}.log",slot,timeout=12000)
    torch.cuda.set_per_process_memory_fraction(.55)
    seed=SEEDS[slot]
    cal=prepare(bank(src,1),seed+21)
    dev=released(root)
    sim=validation(src,seed)
    seen={}
    for tick in CLOCKS:
        for name in CANDIDATES+tuple(s for s in LEAD if s not in CANDIDATES):
            net,m=load(prior,name,slot,tick)
            if not seen:seen=dict(source=m["source"],draw=m["stats"]["draw"])
            assert m["source"]==seen["source"] and m["stats"]["draw"]==seen["draw"]
            models=heads(home,slot,name,tick,cal,net,m)if name in CANDIDATES else {}
            rec=[]
            for source,data in (("Source",sim),("Released",dev)):
                rec.extend(dict(slot=slot,clock=tick,lead=name,data=source,**r)for r in assess(data,net,models))
            f=home/f"{name}_{tick}_{slot}.csv"
            if not f.exists():rows(f,rec)
            ar.put(f.with_suffix(".json"),dict(sha=ar.stamp(f),lead=m["file"],**seen))
            print("tested",tick,name,slot,flush=True)
            del net,models
            purge()
    print("end",slot,flush=True)


def collect(home):
    scores=[]
    for tick in CLOCKS:
        for lead in CANDIDATES+tuple(s for s in LEAD if s not in CANDIDATES):
            data=[]
            for i in range(8):
                f=home/f"{lead}_{tick}_{i}.json"
                from time import time,sleep
                end=time()+8000
                while not f.exists():
                    assert time()<end
                    if (home/f"lane{i}.log").is_file()and "Traceback ("in (home/f"lane{i}.log").read_text():
                        raise RuntimeError(("worker failed",i))
                    sleep(2.)
                data.extend(table(home,f.stem,ar.get(f)["sha"]))
            for group,part in grouped(data,("clock","lead","data","panel","gap","adjust")):
                assert len(part)==8 and {int(d["slot"])for d in part}==set(range(8))
                scores.append(dict(**group,**mean(part,("spatial","full","slope","cosine","empty"))))
            if lead in CANDIDATES:rows(home/(lead+"_"+tick+".csv"),[s for s in scores if s["lead"]==lead and s["clock"]==tick])
            print("summary",tick,lead,len(scores),flush=True)
    rows(home/"scores.csv",scores)
    ar.put(home/"summary.json",dict(sha=ar.stamp(home/"scores.csv"),purpose="development",split=SPLIT))
    print("complete",len(scores),flush=True)


if __name__=="__main__":
    a,b,c=sys.argv[1:]
    if b=="collect":collect(Path(a))
    else:run(Path(a),int(b),Path(c))
