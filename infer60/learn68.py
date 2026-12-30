"""Matched decision fits using one common counterfactual source, for each paired reader."""
import sys
from pathlib import Path
import torch
from reach53.budget import configure,digest,clock,fit,purge
from reach53.schedule import snapshot
from reach53.horizon_policy import source_rule
from reach53.frontier_train import restore
from reach53 import archive as ar
from . import layer68 as law,match68 as readers,train_policy as tp
from .fit import TICKS,sequence,LR
from .transport65 import dataset,M
from .select68 import PRIMARY as RESPONSE
from .decision import TAIL

DESIGN="design68a"


def labels(device):
    group=torch.tensor([3,3,3,3,2,1,2,1],device=device)
    return torch.cat([tp.labels(device),group.repeat_interleave(3*M).repeat(8)])


def audit(home,slot,tick):
    folder=home/DESIGN/tick/str(slot)
    info=ar.get(folder/"source.json")
    reader=readers.verify(home,slot,RESPONSE)
    assert info["reader"]==reader["file"] and info["clock"]==tick
    assert info["source"]!=reader["source"] and info["rows"]==3256320
    records={name:tp.record(folder,slot,name)for name in law.LEARN}
    assert {doc["trial"]for doc,p in records.values()}=={info["trial"]}
    for key in ("seed","batch","draw","lr","steps","limit","ema","check","weight"):
        assert len({doc["stats"][key]for doc,p in records.values()})==1
    return info,records


def restore_all(home,slot,tick,device="cuda"):
    info,records=audit(home,slot,tick)
    prior=torch.tensor(info["source_rule"],device=device,dtype=torch.long)
    nets={k:restore(law.factory(k),p,tick,device)for k,(doc,p)in records.items()}
    return nets,prior


def run(home,dest,slot):
    configure()
    assert slot in range(8) and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.78)
    for name in readers.REFERENCE:readers.verify(home,slot,name)
    data=dataset(home,1)
    groups=labels(data.device)
    key=digest(data)
    assert len(data)==len(groups)==3256320 and set(groups.unique().tolist())==set(range(law.TYPES))
    opts=dict(factory=law.factory,loss_fn=law.objective,lr=LR,batch=128)
    for tick in TICKS[::1 if slot%2==0 else -1]:
        folder=dest/tick/str(slot)
        folder.mkdir(parents=True,exist_ok=True)
        t=clock("cuda")
        net,reader=readers.get(home,slot,RESPONSE,tick)
        trials=tp.values(data,groups,net,slot,tick)
        z=torch.cat([trials,law.truth_column(data)],1)
        assert z.shape[1]==law.WIDTH and torch.isfinite(z).all()
        del trials,net
        doc=dict(reader=reader["file"],clock=tick,source=key,trial=digest(z),rows=len(z),
              source_rule=source_rule(z[:,:TAIL]).tolist(),regime=digest(groups))
        f=folder/"source.json"
        if not f.exists():ar.put(f,dict(doc,seconds=clock("cuda")-t))
        check=ar.get(f)
        assert all(check[k]==v for k,v in doc.items())
        print("prepared",slot,tick,check["seconds"],check["source_rule"],flush=True)
        fit(law.PRIMARY,z,6120933,limit=9.,steps=128,**opts)
        draws=set()
        for k in sequence(law.LEARN,slot):
            purge()
            p=folder/(k+".json")
            if not p.exists():
                net,stats,weights=fit(k,z,tp.seed(slot),limit=tp.SECONDS,steps=tp.STEPS,**opts)
                stamp=snapshot(p.with_suffix(".pt"),weights)
                ar.put(p,dict(stats=stats,trial=doc["trial"],file=stamp))
                del net,weights
            meta,_=tp.record(folder,slot,k)
            assert meta["trial"]==doc["trial"]
            draws.add(meta["stats"]["draw"])
            assert len(draws)==1
            print("complete",slot,tick,k,meta["stats"]["used"][tick],flush=True)
        del z
        audit(home,slot,tick)
    print("end",slot,flush=True)


if __name__=="__main__":
    job,i,root=sys.argv[1:]
    assert job==DESIGN
    run(Path(root),Path(job),int(i))
