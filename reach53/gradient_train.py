"""Run acquisition using only independent synthetic simulations and a frozen Gradient."""
from pathlib import Path
import sys
import torch
from . import archive as ar
from . import census as c,census_controls as k,census_fit as f
from . import disjoint_source as w,medium_source as m
from .aperture_fit import CLOCKS
from .budget import configure,digest,fit,clock,purge
from .gradient_policy import POLICY,ORDERS,build,objective
from .choice_fit import values,strata
from .evaluate import await_fit
from .frontier_train import restore
from .frontier_fit import balanced
from .horizon_policy import source_rule
from .schedule import snapshot,validate_record

from . import path_operator as proposed, census_spatial as spatial

from . import origin as current

from . import gradient as bridge

TRAINED=bridge.ARMS+current.ARMS+proposed.ARMS+c.ARMS+k.CANDIDATES+f.ALL+spatial.NAMES
LIMIT=24.
STEPS=8192
TOTAL=8*(w.ROWS+m.ROWS)


def policy_seed(slot):return 1972741+59*slot


def path(root,name,slot):
    assert name in TRAINED
    if name in bridge.ARMS:return root/"reader59a"/"fit"/f"{name}_{slot}.json"
    if name in current.ARMS:return root/"reader57a"/"fit"/f"{name}_{slot}.json"
    if name in proposed.ARMS:return root/"reader56a"/"fit"/f"{name}_{slot}.json"
    if name in spatial.NAMES:return root/"spatial55a"/"fit"/f"{name}_{slot}.json"
    d="reader55a"if name in f.ALL else "control55a"if name in k.CANDIDATES else "census55a"
    return root/d/"fit"/f"{name}_{slot}.json"


def loader(file,name,slot,seed,is_reader):
    q=ar.get(file)
    assert seed==(f.SEEDS[slot]if is_reader else policy_seed(slot))
    validate_record(q,name,seed,f.LR,f.LIMIT if is_reader else LIMIT,f.STEPS if is_reader else STEPS)
    assert ar.stamp(file.with_suffix(".pt"))==q["file"]
    return q


def reader(root,name,slot,tick,device="cuda"):
    p=path(root,name,slot)
    r=loader(p,name,slot,f.SEEDS[slot],True)
    factory=bridge.Gradient if name in bridge.ARMS else current.Origin if name in current.ARMS else proposed.Field if name in proposed.ARMS else spatial.Spatial if name in spatial.NAMES else c.Census if name in c.ARMS else k.build if name in k.CANDIDATES else f.build
    return restore(factory(name),p,tick,device),r


def policies(home,slot,tick,device="cuda"):
    folder=home/tick/str(slot)
    doc=ar.get(folder/"source.json")
    result={}
    draw=set()
    for name in POLICY:
        p=folder/(name+".json")
        q=loader(p,name,slot,policy_seed(slot),False)
        assert q["trial"]==doc["trial"]
        draw.add(q["stats"]["draw"])
        result[name]=restore(build(name),p,tick,device)
    assert len(draw)==1
    return result,torch.tensor(doc["source_rule"],device=device).long()


def train(home,slot,root):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(root/"reader59a"/f"lane{slot}.log",slot,timeout=38000)
    torch.cuda.set_per_process_memory_fraction(.56)
    data=torch.cat([w.bank(root/"src55a",2),m.bank(root/"medium55a",2)])
    groups=strata(data.device)
    src=digest(data)
    assert len(groups)==len(data)==TOTAL
    seed=policy_seed(slot)
    opts=dict(factory=build,loss_fn=objective,lr=f.LR,batch=128)
    for tick in CLOCKS[::1 if slot%2==0 else -1]:
        folder=home/tick/str(slot)
        t=clock("cuda")
        net,doc=reader(root,TRAINED[0],slot,tick)
        assert doc["source"]!=src
        z=values(data,groups,net)
        info=dict(reader=doc["file"],clock=tick,source=src,trial=digest(z),rows=len(z),
                  source_rule=source_rule(z).tolist(),regime=digest(groups))
        seconds=clock("cuda")-t
        record=folder/"source.json"
        if not record.exists():ar.put(record,dict(info,seconds=seconds))
        v=ar.get(record)
        assert all(v[a]==b for a,b in info.items())
        print("prepared",tick,slot,v["seconds"],v["source_rule"],flush=True)
        del net
        fit(POLICY[0],z,2030959,limit=15.,steps=128,**opts)
        draws=set()
        for name in balanced(POLICY,slot):
            p=folder/(name+".json")
            purge()
            if not p.exists():
                net,s,states=fit(name,z,seed,limit=LIMIT,steps=STEPS,**opts)
                ar.put(p,dict(stats=s,trial=info["trial"],file=snapshot(p.with_suffix(".pt"),states)))
                del net,states
            a=loader(p,name,slot,seed,False)
            assert a["trial"]==info["trial"]
            draws.add(a["stats"]["draw"])
            assert len(draws)==1
            print("policy",tick,name,slot,a["stats"]["used"][tick],flush=True)
        del z
    print("end",slot,flush=True)


if __name__=="__main__":train(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
