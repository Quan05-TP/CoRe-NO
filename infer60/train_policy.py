"""Counterfactual source-only training of pilot rules, no held-out access."""
from pathlib import Path
import torch,sys
from reach53 import archive as ar
from reach53.frontier_train import restore
from reach53.schedule import snapshot,validate_record
from reach53.budget import configure,digest,fit,clock,purge
from reach53.aperture_source import choose
from reach53.choice_fit import strata
from reach53.horizon_policy import source_rule
from .decision import N,LENGTH,TAIL,METHODS,MAIN,model,objective,outcomes,decide
from .fit import load,sequence,LR,TICKS,SEEDS
from .solver import PRIMARY
from .sources import study,BLOCK

SECONDS=60.
STEPS=16384


def seed(slot):
    return 6115203+79*slot


def labels(device):
    new=torch.tensor([0,1,0,3,0,1,2,2],device=device).repeat_interleave(3*BLOCK).repeat(8)
    return torch.cat([strata(device),new])


def record(folder,slot,name):
    f=folder/(name+".json")
    doc=ar.get(f)
    validate_record(doc,name,seed(slot),LR,SECONDS,STEPS)
    assert doc["file"]==ar.stamp(f.with_suffix(".pt"))
    return doc,f


def policies(folder,slot,tick,device="cuda"):
    base=folder/tick/str(slot)
    raw=ar.get(base/"source.json")
    draw=set()
    models={}
    for name in METHODS:
        doc,f=record(base,slot,name)
        assert doc["trial"]==raw["trial"]
        draw.add(doc["stats"]["draw"])
        models[name]=restore(model(name),f,tick,device)
    assert len(draw)==1
    return models,torch.tensor(raw["source_rule"],device=device).long()


@torch.no_grad()
def values(data,groups,net,slot,tick):
    assert len(groups)==len(data)
    assert data.shape[1]==333
    # Fuse six worlds of one batch. Prepare labels once per reader endpoint.
    rows=[]
    for i,x in enumerate(data.split(256)):
        n=len(x)
        act=torch.arange(N,device=data.device).expand(n,-1)
        packets=torch.stack([choose(x,a)for a in act.unbind(1)],1)
        pred=net(packets.reshape(-1,77)).reshape(n,N,16)
        rows.append(outcomes(x,pred))
        if i%2000==0:
            torch.cuda.synchronize()
            print("worlds",slot,tick,i*256,len(data),flush=True)
    v=torch.cat([data[:,:LENGTH],groups[:,None].float(),torch.cat(rows)],1)
    assert v.shape==(len(data),TAIL+6*N) and torch.isfinite(v).all()
    return v


def run(root,dest,slot,readers):
    configure()
    assert slot in range(8) and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.78)
    data=study(root,1)
    groups=labels(data.device)
    src=digest(data)
    assert len(groups)==len(data)
    opts=dict(factory=model,loss_fn=objective,lr=LR,batch=128)
    for tick in TICKS[::1 if slot%2==0 else -1]:
        folder=dest/tick/str(slot)
        t=clock("cuda")
        net,weights=load(readers,slot,PRIMARY,tick)
        assert weights["source"]!=src
        z=values(data,groups,net,slot,tick)
        doc=dict(reader=weights["file"],clock=tick,source=src,trial=digest(z),rows=len(z),
                 source_rule=source_rule(z[:,:TAIL]).tolist(),regime=digest(groups))
        key=folder/"source.json"
        if not key.exists():ar.put(key,dict(doc,seconds=clock("cuda")-t))
        meta=ar.get(key)
        assert all(meta[k]==v for k,v in doc.items())
        print("prepared",slot,tick,meta["seconds"],meta["source_rule"],flush=True)
        del net
        fit(MAIN,z,6120933,limit=9.,steps=128,**opts)
        tracks=set()
        for name in sequence(METHODS,slot):
            purge()
            p=folder/(name+".json")
            if not p.exists():
                net,stats,weights=fit(name,z,seed(slot),limit=SECONDS,steps=STEPS,**opts)
                ar.put(p,dict(stats=stats,trial=doc["trial"],file=snapshot(p.with_suffix(".pt"),weights)))
                del net,weights
            check,_=record(folder,slot,name)
            assert check["trial"]==doc["trial"]
            tracks.add(check["stats"]["draw"])
            assert len(tracks)==1
            print("complete",slot,tick,name,check["stats"]["used"][tick],flush=True)
        del z
    print("end",slot,flush=True)


if __name__=="__main__":
    folder,idx,home,reader=sys.argv[1:]
    run(Path(home),Path(folder),int(idx),Path(reader))
