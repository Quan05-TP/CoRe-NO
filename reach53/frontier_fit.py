"""Matched reader trials. Training labels come exclusively from source stage 0."""
from pathlib import Path
import random
import sys

import numpy as np
import torch

from . import archive as ar
from .aperture_fit import bank,fixed_actions
from .aperture_reader import objective
from .budget import configure,digest,fit,purge
from .evaluate import await_fit
from .frontier_source import SLOTS,COUNT,REGIMES,WIDTH
from .horizon_readers import ALL,build
from .schedule import snapshot,validate_record

SEEDS=(771241,771253,771259,771269,771277,771289,771301,771307)
STEPS=16384
SECONDS=90.
LR=.00054


def source(folder,stage,device="cuda"):
    assert stage in (0,1,2)
    arrays=[]
    for slot in range(SLOTS):
        f=folder/f"trial{stage}_{slot}.npy"
        doc=ar.get(f.with_suffix(".json"))
        assert (doc["stage"],doc["slot"],doc["count"])==(stage,slot,COUNT)
        assert doc["sha"]==ar.stamp(f) and tuple(doc["groups"])==tuple(REGIMES)
        rows=np.load(f,allow_pickle=False)
        assert rows.shape==(COUNT,WIDTH)and rows.dtype==np.float32
        arrays.append(torch.from_numpy(rows).to(device))
    return torch.cat(arrays)


def balanced(names,slot):
    # For 16 methods, each gets 8 distinct positions over 8 lanes.
    a=list(names)
    random.Random(317015).shuffle(a)
    k=slot*len(a)//SLOTS
    return a[k:]+a[:k]


def train(home,slot,forge,old,prior,methods=ALL,factory=build,loss=objective):
    configure()
    assert slot in range(SLOTS)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    for k in range(SLOTS):await_fit(forge/f"lane{k}.log",k,timeout=12000)
    await_fit(prior/f"lane{slot}.log",slot,timeout=27000)
    torch.cuda.set_per_process_memory_fraction(.48)
    out=home/"fit"
    out.mkdir(exist_ok=True)
    seed=SEEDS[slot]
    data=torch.cat((bank(old/"source",0),source(forge,0)))
    key=digest(data)
    data=fixed_actions(data,seed)
    plan=digest(data[:,-1])
    opts=dict(factory=factory,loss_fn=loss,lr=LR,batch=128)
    fit(methods[0],data,59417,limit=4.,steps=128,**opts)
    draw=None
    for name in balanced(methods,slot):
        f=out/f"{name}_{slot}.json"
        t=f.with_suffix(".pt")
        purge()
        if not f.exists():
            model,stats,states=fit(name,data,seed,limit=SECONDS,steps=STEPS,**opts)
            ar.put(f,dict(source=key,actions=plan,stats=stats,file=snapshot(t,states)))
            del model,states
        m=ar.get(f)
        validate_record(m,name,seed,LR,SECONDS,STEPS)
        assert (key,plan,ar.stamp(t))==(m["source"],m["actions"],m["file"])
        if draw is None:draw=m["stats"]["draw"]
        assert m["stats"]["draw"]==draw
        print("checked",slot,name,m["stats"]["used"],flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":
    home,slot,forge,old=sys.argv[1:]
    train(Path(home),int(slot),Path(forge),Path(old),Path(forge))
