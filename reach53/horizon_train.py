"""Fit separate policies for both reader checkpoints on a disjoint simulation bank."""
from pathlib import Path
import time,sys,random
import torch
from . import archive
from .budget import fit,configure,purge,digest,clock
from .schedule import snapshot,validate_record
from .aperture_fit import bank,SEEDS,CLOCKS,STEPS,SECONDS
from .horizon_readers import build
from .horizon_policy import Choose,counterfactuals,objective,POLICY,source_rule
from .evaluate import await_fit

PS=8192
PT=28.
LR=.00054


def load_record(f,name,slot,seed,reader):
    m=archive.get(f)
    validate_record(m,name,seed,LR,SECONDS if reader else PT,STEPS if reader else PS)
    path=f.with_suffix(".pt")
    assert m["file"]==archive.stamp(path)
    return m


def reader(home,name,slot,tick,device="cuda"):
    p=home/"fit"/f"{name}_{slot}.json"
    m=load_record(p,name,slot,SEEDS[slot],True)
    states=torch.load(p.with_suffix(".pt"),map_location="cpu",weights_only=True)
    net=build(name)
    net.load_state_dict(states[tick])
    return net.to(device).eval(),m


def policy_seed(slot):return 661819+37*slot


def policies(home,slot,tick,device="cuda"):
    folder=home/tick/str(slot)
    meta=archive.get(folder/"source.json")
    models={}
    draws=set()
    for name in POLICY:
        f=folder/(name+".json")
        m=load_record(f,name,slot,policy_seed(slot),False)
        assert m["trial"]==meta["trial"]
        draws.add(m["stats"]["draw"])
        states=torch.load(f.with_suffix(".pt"),map_location="cpu",weights_only=True)
        q=Choose(name)
        q.load_state_dict(states[tick])
        models[name]=q.to(device).eval()
    assert len(draws)==1
    return models,torch.tensor(meta["source_rule"],device=device).long()


def train(root,slot,home,prior):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(prior/f"lane{slot}.log",slot,timeout=54000)
    torch.cuda.set_per_process_memory_fraction(.45)
    sample=bank(home/"source",1)
    bank_key=digest(sample)
    seed=policy_seed(slot)
    opts=dict(lr=LR,batch=128,factory=Choose,loss_fn=objective)
    for tick in CLOCKS[::1 if slot%2==0 else -1]:
        folder=root/tick/str(slot)
        start=clock("cuda")
        model,info=reader(home,"Chord",slot,tick)
        assert info["source"]!=bank_key
        trial=counterfactuals(sample,model)
        elapsed=clock("cuda")-start
        meta=dict(reader=info["file"],clock=tick,source=bank_key,trial=digest(trial),
                  source_rule=source_rule(trial).cpu().tolist(),rows=len(trial))
        doc=folder/"source.json"
        if not doc.exists():archive.put(doc,dict(meta,seconds=elapsed))
        loaded=archive.get(doc)
        assert all(loaded[k]==v for k,v in meta.items())
        print("trial",slot,tick,round(elapsed,3),meta["source_rule"],flush=True)
        del model
        fit("Both",trial,833201,limit=3.,steps=128,**opts)
        names=list(POLICY)
        random.Random(9925037).shuffle(names)
        draws=set()
        for name in names[slot:]+names[:slot]:
            path=folder/(name+".json")
            purge()
            if not path.exists():
                net,stats,states=fit(name,trial,seed,limit=PT,steps=PS,**opts)
                archive.put(path,dict(stats=stats,trial=meta["trial"],file=snapshot(path.with_suffix(".pt"),states)))
                del net,states
            q=load_record(path,name,slot,seed,False)
            assert q["trial"]==meta["trial"]
            draws.add(q["stats"]["draw"])
            assert len(draws)==1
            print("policy",slot,tick,name,q["stats"]["used"][tick],flush=True)
        del trial
    print("end",slot,flush=True)


if __name__=="__main__":train(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
