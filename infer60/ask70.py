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
from . import decision70 as rule,pay70 as anchor,mechanics70 as fresh,hull70 as head
from . import exterior70 as ex,episodes69 as data,fields70 as world,fit as bank

FOLDER="regret70a"
HEAD="Tangent"
POLICY="RegretField"
LIMIT=51.
STEPS=16384
RATE=.00054
SEED=709801


def folder(home,slot,tick):
    assert tick in bank.TICKS and slot in range(8)
    return home/FOLDER/tick/str(slot)


@torch.no_grad()
def create(g,h,q,y,net,model):
    x,r=data.gather(h,g)
    ix=torch.as_tensor(world.locations(g)[2],device=q.device)
    pilot=q[:,ix[0,:27]]
    loss=[]
    history=[]
    for a in range(6):
        z,u,old=ex.encode(g,a,x[:,:,a],r,q[:,None,ix[a]],net)
        pred=model(z[:,0])[0]*u[:,0]
        history.append(head.risk(old[0]-r.unsqueeze(-2)))
        loss.append(head.risk(pred-y))
    # Contrast six counterfactuals on the exact same synthetic query.
    # Pilot and old history provide the only policy inputs.
    inputs=rule.assemble(g,x,pilot[:,None],torch.stack(history,2))[:,0]
    outcomes=torch.stack(loss+[head.risk(y)],1)
    scale=rule.old.pilot(pilot)[0]
    # Saturation is an explicit source objective, never a target metric.
    den=torch.maximum(scale,.2*outcomes.amax(1,True)).clamp_min(1.e-16)
    return torch.cat((inputs,outcomes/den),1)


@torch.no_grad()
def examples(home,slot,tick):
    start=clock("cuda")
    net,doc=fresh.get(home,slot,anchor.BASE,tick)
    model,d=anchor.get(home,slot,HEAD,tick)
    rows=[]
    sources=[]
    blocks={g:[]for g in world.GAPS}
    for g,h,q,y,_,cert in anchor.jobs(home,slot,1):
        v=create(g,h,q,y,net,model)
        rows.append(v)
        blocks[g].append(v[:,-7:-1])
        sources.append(cert)
        if len(sources)%16==0:print("trial_cache",slot,tick,len(sources),flush=True)
    prior={str(g):int(torch.cat(v).mean(0).argmin())for g,v in blocks.items()}
    z=torch.cat(rows)
    assert z.shape==(49152,rule.FEATURES+7) and torch.isfinite(z).all()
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
