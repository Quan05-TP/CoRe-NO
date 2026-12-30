"""Paired training of signed response readouts and direct, same-budget controls."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from reach53 import archive as ar
from reach53.budget import configure,fit,digest,purge
from reach53.frontier_train import restore
from reach53.schedule import validate_record,snapshot
from . import fresh69,episodes69 as data,world69 as world,fit as bank
from . import heads69 as head,secant69 as sec

FOLDER="adapters69a"
BASE="MeanShell"
LIMIT=74.
STEPS=16384
RATE=.00054


@torch.no_grad()
def examples(home,slot,tick):
    device="cuda"
    anchor,proof=fresh69.get(home,slot,BASE,tick,device)
    rows=[]
    sources=[]
    for offset in fresh69.OFFSETS:
        j=(slot+offset)%8
        for g in world.GAPS:
            for k in range(len(world.KINDS)):
                (h,q,y),sha=data.raw("fit",home,g,j,k,device)
                doc,file=data.record(home,j,"fit",g,k)
                n=len(h)
                src=ar.load(file,doc["sha"])
                act=data.draw("fit",j,g,k,n)
                assert doc["raw"]==sha and np.array_equal(src["action"],act)
                z=torch.tensor(src["z"],device=device)
                ix=torch.tensor(world.locations(g)[2],device=device)
                packet,scale=data.packets(q,ix,g)
                assert torch.equal(z,packet[np.arange(n),act])
                pv=anchor(z)*scale[np.arange(n),act]
                x,r=data.gather(h,g)
                row=torch.empty((n,head.SIZE+33),device=device)
                for a in range(6):
                    i=torch.as_tensor(np.flatnonzero(act==a),device=device)
                    u,info,hist,moves=sec.estimate(g,a,x[i,:,a],r[i],q[i][:,None,ix[a]])
                    u=u[:,0]
                    p=pv[i]
                    feature=head.package(z[i],p,u,info[:,0],hist[:,0],moves[:,0])
                    target=data.meanfree(y[i])/u
                    # Label in physical units, frozen anchor, and mean offset.
                    row[i]=torch.cat((feature,target,data.meanfree(p)/u,(p-y[i]).mean(-1,True)/u),-1)
                rows.append(row)
                sources.append((j,g,k,doc["sha"],sha))
            print("cache",slot,tick,j,g,len(rows),flush=True)
    r=torch.cat(rows)
    assert r.shape==(393216,head.SIZE+33) and torch.isfinite(r).all()
    ref=ar.get(home/fresh69.FOLDER/(str(slot)+"_source.json"))
    assert ref["sources"]==list(map(list,sources))
    return r,dict(base=proof["file"],source=ref["key"],actions=ref["action"],
                  base_clock=tick,key=digest(r),shape=list(r.shape))


def path(home,slot,tick):
    assert slot in range(8)and tick in bank.TICKS
    return home/FOLDER/tick/str(slot)


def verify(home,slot,name,tick):
    assert name in head.HEADS
    folder=path(home,slot,tick)
    src=ar.get(folder/"data.json")
    doc=ar.get(folder/(name+".json"))
    fixed,_=fresh69.verify(home,slot,BASE)
    assert src["base"]==fixed["file"] and src["source"]==fixed["source"]
    assert src["actions"]==fixed["actions"] and src["base_clock"]==tick
    assert doc["key"]==src["key"] and doc["base"]==src["base"]
    validate_record(doc,name,head.SEED+slot,RATE,LIMIT,STEPS)
    p=folder/(name+".pt")
    assert ar.stamp(p)==doc["file"]
    return doc,p


def get(home,slot,name,tick,device="cuda"):
    doc,p=verify(home,slot,name,tick)
    return restore(head.Readout(name),p,tick,device),doc


def run(home,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.79)
    opts=dict(factory=head.Readout,loss_fn=head.objective,lr=RATE,batch=128)
    orders=set()
    for tick in bank.TICKS:
        folder=path(home,slot,tick)
        folder.mkdir(exist_ok=True,parents=True)
        begin=time.monotonic()
        z,r=examples(home,slot,tick)
        f=folder/"data.json"
        if not f.exists():ar.put(f,dict(r,load_seconds=time.monotonic()-begin))
        assert all(ar.get(f)[k]==v for k,v in r.items())
        print("data",slot,tick,r["key"],ar.get(f)["load_seconds"],flush=True)
        fit("Transport",z,691441,limit=4.,steps=128,**opts)
        for name in ("Transport",*bank.sequence(head.HEADS[1:],slot)):
            purge()
            file=folder/(name+".json")
            if not file.exists():
                net,stats,weights=fit(name,z,head.SEED+slot,limit=LIMIT,steps=STEPS,**opts)
                ar.put(file,dict(base=r["base"],key=r["key"],stats=stats,
                                 file=snapshot(file.with_suffix(".pt"),weights)))
                del net,weights
            v,_=verify(home,slot,name,tick)
            orders.add(v["stats"]["draw"])
            assert len(orders)==1
            print("complete",slot,tick,name,v["stats"]["used"],flush=True)
        del z
        purge()
    print("end",slot,flush=True)


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    assert job==FOLDER
    run(Path(home),int(i))
