"""Estimate decision value with source-only interventions on every layout.

The cost of evaluating all six worlds is a source generation/training cost.
No secondary measurement is present in a policy input at test time.
"""
from pathlib import Path
import sys,time,torch,numpy as np
from reach53 import archive as ar
from reach53.budget import configure,digest,purge,fit,clock
from reach53.schedule import validate_record,snapshot
from reach53.frontier_train import restore
from . import innovation69 as rule,meta69 as anchor,fresh69 as fresh,heads69 as head
from . import secant69 as response,episodes69 as data,world69 as world,fit as bank

FOLDER="purchase69a"
HEAD="Transport"
POLICY="Innovation"
LIMIT=60.
STEPS=16384
RATE=.00054
OFFSET=(0,1)
SEED=694421


def folder(home,slot,tick):
    assert tick in bank.TICKS and slot in range(8)
    return home/FOLDER/tick/str(slot)


def estimate(g,a,x,y,v,z,p):
    # Only features obtainable from the purchased action and exterior.
    u,info,hist,moves=response.estimate(g,a,x,y,v)
    b,j=v.shape[:2]
    inputs=head.package(z.reshape(b*j,77),p.reshape(-1,16),u.reshape(-1,1),
             info.reshape(-1,10),hist.reshape(-1,31),moves.reshape(-1,7,16))
    return inputs,u


def use(model,inputs,u,p):
    y,conf=model(inputs)
    return p.mean(-1,True)+u*y.view_as(p),conf.view(*p.shape[:-1],4)


@torch.no_grad()
def create(g,h,q,y,net,model):
    x,r=data.gather(h,g)
    ix=torch.as_tensor(world.locations(g)[2],device=q.device)
    pilot=q[:,ix[0,:27]]
    inputs=rule.explain(g,x,r,pilot[:,None])[:,0]
    z,scale=data.packets(q,ix,g)
    out=[]
    for a in range(6):
        z0=z[:,a].contiguous()
        base=net(z0)*scale[:,a]
        packed,u=estimate(g,a,x[:,:,a],r,q[:,ix[a]][:,None],z0,base)
        v,conf=use(model,packed,u,base[:,None])
        out.append(v[:,0])
    v=torch.stack(out+[torch.zeros_like(y)],1)
    # One shared weight for all layouts. Stabilize extremes during fitting.
    loss=data.energy(data.meanfree(y[:,None]-v)).squeeze(-1)
    radius=rule.pilot(pilot)[0]
    den=torch.maximum(radius,.10*loss.max(1,True).values)
    row=torch.cat((inputs,loss/den),1)
    return row


@torch.no_grad()
def examples(home,slot,tick):
    start=clock("cuda")
    net,doc=fresh.get(home,slot,anchor.BASE,tick)
    model,d=anchor.get(home,slot,HEAD,tick)
    rows=[]
    sources=[]
    prior={}
    for g in world.GAPS:
        blocks=[]
        for off in OFFSET:
            j=(slot+off)%8
            for k in range(len(world.KINDS)):
                (h,q,y),hs=data.raw("choice",home,g,j,k,"cuda")
                batches=zip(h.split(1024),q.split(1024),y.split(1024))
                v=torch.cat([create(g,*part,net,model) for part in batches])
                assert v.shape==(len(h),rule.FEATURES+rule.TARGETS)and torch.isfinite(v).all()
                rows.append(v)
                blocks.append(v[:,-7:-1])
                sources.append([j,g,k,hs])
            print("counterfactual",slot,tick,g,j,len(rows),flush=True)
        prior[str(g)]=int(torch.cat(blocks).mean(0).argmin())
    z=torch.cat(rows)
    assert z.shape==(196608,rule.FEATURES+7)
    return z,dict(base=doc["file"],adapter=d["file"],trial=digest(z),sources=sources,
                  prior=prior,shape=list(z.shape),slot=slot,tick=tick),clock("cuda")-start


def record(home,slot,tick,name):
    assert name in rule.STRATEGIES
    root=folder(home,slot,tick)
    info=ar.get(root/"source.json")
    doc=ar.get(root/(name+".json"))
    assert info["slot"]==slot and info["tick"]==tick and doc["trial"]==info["trial"]
    assert info["adapter"]==anchor.verify(home,slot,HEAD,tick)[0]["file"]
    assert info["base"]==fresh.verify(home,slot,anchor.BASE)[0]["file"]
    file=root/(name+".pt")
    validate_record(doc,name,SEED+slot,RATE,LIMIT,STEPS)
    assert ar.stamp(file)==doc["file"]
    return doc,file


def get(home,slot,tick,name,device="cuda"):
    doc,f=record(home,slot,tick,name)
    return restore(rule.Decision(name),f,tick,device),doc


def run(home,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.77)
    opts=dict(factory=rule.Decision,loss_fn=rule.objective,lr=RATE,batch=128)
    orders=set()
    for tick in bank.TICKS:
        root=folder(home,slot,tick)
        root.mkdir(parents=True,exist_ok=True)
        z,r,t=examples(home,slot,tick)
        f=root/"source.json"
        if not f.exists():ar.put(f,dict(r,seconds=t))
        assert all(ar.get(f)[k]==v for k,v in r.items())
        print("trial",tick,slot,r["trial"],r["prior"],t,flush=True)
        fit(POLICY,z,695553,limit=4.,steps=128,**opts)
        for name in (POLICY,*bank.sequence(rule.STRATEGIES[1:],slot)):
            purge()
            file=root/(name+".json")
            if not file.exists():
                net,stats,weights=fit(name,z,SEED+slot,limit=LIMIT,steps=STEPS,**opts)
                ar.put(file,dict(trial=r["trial"],stats=stats,
                                 file=snapshot(file.with_suffix(".pt"),weights)))
                del net,weights
            v,_=record(home,slot,tick,name)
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
