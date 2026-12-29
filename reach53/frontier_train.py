"""Same sample and action ledger per seed. Fit policies on the second source bank."""
from pathlib import Path
import sys

import torch
from . import archive as ar
from .aperture_fit import bank,CLOCKS
from .budget import fit,configure,purge,digest,clock
from .evaluate import await_fit
from .frontier import Ray,ARMS
from .frontier_fit import SEEDS,SECONDS,STEPS,LR,source,ALL,balanced
from .frontier_policy import POLICY,build,rewards,objective,BASE
from .frontier_source import SLOTS,COUNT
from .horizon_policy import source_rule
from .horizon_readers import build as control
from .schedule import snapshot,validate_record

PS=8192
PT=32.
TRAINED=ARMS+ALL
TOTAL=BASE+SLOTS*COUNT


def policy_seed(slot):return 893173+41*slot


def verify(f,name,slot,is_reader):
    s=ar.get(f)
    validate_record(s,name,SEEDS[slot]if is_reader else policy_seed(slot),LR,
                    SECONDS if is_reader else PT,STEPS if is_reader else PS)
    assert ar.stamp(f.with_suffix(".pt"))==s["file"]
    return s


def path(roots,name,slot):
    assert name in TRAINED
    return roots[int(name not in ARMS)]/"fit"/f"{name}_{slot}.json"


def restore(net,f,tick,device="cuda"):
    assert tick in CLOCKS
    st=torch.load(f.with_suffix(".pt"),map_location="cpu",weights_only=True)
    net.load_state_dict(st[tick])
    return net.to(device).eval()


def reader(roots,name,slot,tick,device="cuda"):
    f=path(roots,name,slot)
    s=verify(f,name,slot,True)
    net=Ray(name)if name in ARMS else control(name)
    return restore(net,f,tick,device),s


def policies(home,slot,tick,device="cuda"):
    folder=home/tick/str(slot)
    meta=ar.get(folder/"source.json")
    models={}
    draws=set()
    for name in POLICY:
        f=folder/(name+".json")
        m=verify(f,name,slot,False)
        assert m["trial"]==meta["trial"]
        draws.add(m["stats"]["draw"])
        models[name]=restore(build(name),f,tick,device)
    assert len(draws)==1
    return models,torch.tensor(meta["source_rule"],device=device).long()


def train(root,slot,home,old,forge,base,prior):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(prior/f"lane{slot}.log",slot,timeout=54000)
    torch.cuda.set_per_process_memory_fraction(.48)
    sample=torch.cat((bank(old/"source",1),source(forge,1)))
    src=digest(sample)
    assert len(sample)==TOTAL
    seed=policy_seed(slot)
    opts=dict(lr=LR,batch=128,factory=build,loss_fn=objective)
    for tick in CLOCKS[::1 if slot%2==0 else -1]:
        folder=root/tick/str(slot)
        t=clock("cuda")
        model,info=reader((home,base),ARMS[0],slot,tick)
        assert info["source"]!=src
        trial=rewards(sample,model)
        meta=dict(reader=info["file"],clock=tick,source=src,trial=digest(trial),
                  source_rule=source_rule(trial).cpu().tolist(),rows=len(trial))
        elapsed=clock("cuda")-t
        doc=folder/"source.json"
        if not doc.exists():ar.put(doc,dict(meta,seconds=elapsed))
        old_meta=ar.get(doc)
        assert all(old_meta[k]==v for k,v in meta.items())
        print("trial",slot,tick,round(elapsed,3),meta["source_rule"],flush=True)
        del model
        fit(POLICY[0],trial,893153,limit=3.,steps=128,**opts)
        draws=set()
        for name in balanced(POLICY,slot):
            f=folder/(name+".json")
            purge()
            if not f.exists():
                net,stats,states=fit(name,trial,seed,limit=PT,steps=PS,**opts)
                ar.put(f,dict(stats=stats,trial=meta["trial"],file=snapshot(f.with_suffix(".pt"),states)))
                del net,states
            q=verify(f,name,slot,False)
            assert q["trial"]==meta["trial"]
            draws.add(q["stats"]["draw"])
            assert len(draws)==1
            print("policy",slot,tick,name,q["stats"]["used"][tick],flush=True)
        del trial
    print("end",slot,flush=True)


if __name__=="__main__":train(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
