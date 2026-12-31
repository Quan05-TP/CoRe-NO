"""Paired A800 runs. A test record is never a training or tuning example."""
from pathlib import Path
import sys,time
import torch
from reach53.budget import configure,fit,clock,digest,purge,RATES
from reach53.schedule import snapshot
from .registry import ar
from . import source74 as sim,network80 as net,layout74 as l

LIMIT=180.
UPDATES=32768
BATCH=128
SEED=804102121
FIT="train80a"


def corpus(home,i,role):
    rows=[]
    for g in l.GAPS:
        for k in range(len(sim.KINDS)):
            h,x,y=sim.fetch(home,i,role,g,k)
            rows.extend(net.normalized(a,b,g,c)for a,b,c in zip(
                h.split(256),x[:,0].split(256),y.split(256)))
    data=torch.cat(rows)
    assert data.shape==(sim.TOTAL,net.FEATURES+16) and data.isfinite().all()
    return data


@torch.no_grad()
def evaluate(model,rows):
    pred=torch.cat([model(row[:,:net.FEATURES])for row in rows.split(512)])
    y=rows[:,net.FEATURES:]
    assert pred.isfinite().all()
    return [float(net.objective(a,b))for a,b in zip(pred.chunk(2),y.chunk(2))]


def make_path(root,slot,arm,r):
    return root/(arm+f"_{slot}_{r}")


def train(root,i,home,smoke=False,arms=None,factory=net.make,loss=net.loss):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    begin=clock("cuda")
    src=corpus(home,i,"field")
    prep=clock("cuda")-begin
    val=corpus(home,i,"choice")
    print("inputs",i,src.shape,round(prep,3),round(clock("cuda")-begin,3),flush=True)
    info=dict(train=digest(src),valid=digest(val),slot=i,prepare=prep)
    arms=net.ARMS if arms is None else arms
    for r in ((1,)if smoke else (1,0,2)):
        for k in range(len(arms)):
            arm=arms[(k+i+r-1)%len(arms)]
            path=make_path(root,i,arm,r)
            if path.with_suffix(".json").exists():
                assert ar.get(path.with_suffix(".json"))["sha"]==ar.stamp(path.with_suffix(".pt"))
                continue
            purge()
            print("start",i,arm,r,round(clock("cuda")-begin,2),flush=True)
            model,stats,states=fit(arm,src,seed=SEED+i,lr=RATES[r],
                        limit=6. if smoke else LIMIT,steps=256 if smoke else UPDATES,
                        batch=BATCH,check=64,weight=0.,factory=factory,loss_fn=loss)
            v={}
            for label,state in states.items():
                model.load_state_dict(state,strict=True)
                v[label]=evaluate(model,val[:1024]if smoke else val)
            del model
            sig=snapshot(path.with_suffix(".pt"),states)
            del states
            ar.put(path.with_suffix(".json"),dict(**info,rate=r,stats=stats,loss=v,sha=sig))
            print("done",i,arm,r,stats["used"],v,round(clock("cuda")-begin,3),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    job,slot,path,*mode=sys.argv[1:]
    train(Path(job),int(slot),Path(path),mode==["quick"])
