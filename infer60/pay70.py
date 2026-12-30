"""Train a conditional risk surface on disjoint numerical realizations."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from reach53 import archive as ar
from reach53.budget import configure,fit,digest,purge
from reach53.frontier_train import restore
from reach53.schedule import validate_record,snapshot
from . import mechanics70 as base,fields70 as sim,episodes69 as data,fit as bank
from . import hull70 as head,exterior70 as ex

FOLDER="surface70a"
BASE="MeanShell"
LIMIT=59.
STEPS=16384
RATE=.00054
COUNT=512


def jobs(home,slot,stage,role="choose",block=256):
    # Disjoint solution IDs for reconstruction and purchase fitting.
    # Two bands with matching stride distributions. Full source panels
    # are generated in advance, only training rows are costed here.
    assert stage in (0,1,2)
    assert role==("dev"if stage==2 else "choose")
    for k in range(len(sim.KINDS)):
        for off in range(8):
            j=(slot+off)%8
            for b in range(1 if stage==2 else 2):
                path=sim.path(home,role,j,k,b)
                d=ar.get(path.with_suffix(".json"))
                assert d["seed"]==sim.seed(role,j,k,b)
                raw=ar.load(path.with_suffix(".npz"),d["sha"])
                for g in sim.GAPS:
                    rng=np.random.default_rng(d["seed"]+g*3622145+slot*1300421+stage)
                    ids=np.arange(sim.N*sim.COPIES).reshape(sim.N,sim.COPIES)
                    pool=ids[stage::2]if stage<2 else ids
                    n=(COUNT,256,128)[stage]
                    index=rng.permutation(pool.reshape(-1))[:n]
                    action=rng.permutation(np.arange(n)%6)
                    ax=rng.permutation(6)
                    code=ax[action]
                    # Keep everything grouped by action during head fitting.
                    if stage==0:
                        order=np.argsort(code,kind="stable")
                        index,code=index[order],code[order]
                    else:code=np.zeros_like(code)
                    h,q,y=(torch.as_tensor(raw[v+str(g)][index],device="cuda")for v in ("h","q","y"))
                    cert=[role,j,k,b,g,d["sha"],ar.sha(index.tobytes()),ar.sha(code.tobytes())]
                    yield g,h,q,y,code,cert


@torch.no_grad()
def examples(home,slot,tick):
    anchor,proof=base.get(home,slot,BASE,tick)
    rows=[]
    sources=[]
    for g,h,q,y,code,rec in jobs(home,slot,0):
        sources.append(rec)
        x,r=data.gather(h,g)
        index=torch.as_tensor(sim.locations(g)[2],device=q.device)
        for a in range(6):
            i=torch.as_tensor(np.where(code==a)[0],device=q.device)
            z,u,_=ex.encode(g,a,x[i,:,a],r[i],q[i][:,None,index[a]],anchor)
            rows.append(torch.cat((z[:,0],y[i]/u[:,0]),-1))
        if len(sources)%16==0:print("cache",slot,tick,len(sources),flush=True)
    z=torch.cat(rows)
    assert z.shape==(192*COUNT,head.INPUT+16)and torch.isfinite(z).all()
    return z,dict(key=digest(z),base=proof["file"],base_clock=tick,
        inputs=proof["source"],source=sources,shape=list(z.shape))

def path(home,slot,tick):
    assert slot in range(8)and tick in bank.TICKS
    return home/FOLDER/tick/str(slot)


def verify(home,slot,name,tick):
    assert name in head.HEADS
    folder=path(home,slot,tick)
    src=ar.get(folder/"data.json")
    doc=ar.get(folder/(name+".json"))
    fixed,_=base.verify(home,slot,BASE)
    assert src["base"]==fixed["file"] and src["inputs"]==fixed["source"]
    assert src["base_clock"]==tick
    assert doc["key"]==src["key"] and doc["base"]==src["base"]
    validate_record(doc,name,head.SEED+slot,RATE,LIMIT,STEPS)
    p=folder/(name+".pt")
    assert ar.stamp(p)==doc["file"]
    return doc,p


def get(home,slot,name,tick,device="cuda"):
    doc,p=verify(home,slot,name,tick)
    return restore(head.Hull(name),p,tick,device),doc


def run(home,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.79)
    opts=dict(factory=head.Hull,loss_fn=head.objective,lr=RATE,batch=128)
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
        fit("Tangent",z,706771,limit=4.,steps=128,**opts)
        for name in ("Tangent",*bank.sequence(head.HEADS[1:],slot)):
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
