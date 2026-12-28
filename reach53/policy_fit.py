"""Fit an observation policy after freezing a reader on synthetic data alone."""
from pathlib import Path
import json
import random
import sys
import time
import numpy as np
import torch

from .budget import configure, purge, fit, digest, report, clock
from .decision import Design
from .actions import (POLICY, Paired, loss, paired_labels, collect,
                      fixed, assess, counterfactual_law, choices)
from .source import SEEDS
from .schedule import wait_lane, snapshot, COSTS
from .pilot import build
from .archive import get, stamp
from .utility import shared, cost, paired
from .small import old_state
from .design_study import old_data

POLICY_LR=.00054
POLICY_STEPS=8192
POLICY_TIME=35.


def restored(root,method,slot,tick,device):
    f=root/"models"/f"{method}_{slot}.pt"
    q=get(f.with_suffix(".json"))
    assert q["file"]==stamp(f) and q["slot"]==slot
    assert q["stats"]["model"]==method and q["stats"]["seed"]==SEEDS[slot]
    net=build(method)
    net.load_state_dict(old_state(f,"cpu")[tick])
    return net.to(device).eval()


def setup(dest,slot,reader,tag,phase,device,blocks=16,n=128,reps=4):
    start=clock(device)
    design=Design().to(device)
    print("labels",slot,tag,flush=True)
    src=collect(phase,slot,device,blocks,n,reps)
    data=paired_labels(reader,design,src,device)
    stamp_train=digest(data)
    default=fixed(data)
    print("labeled",tag,slot,len(data),stamp_train,default.tolist(),round(clock(device)-start,2),flush=True)
    hold=collect(phase+1,slot,device,blocks,n//2,1)
    valid=paired_labels(reader,design,hold,device)
    stamp_valid=digest(valid)
    tagdir=dest/tag
    tagdir.mkdir(parents=True,exist_ok=True)
    info=tagdir/f"source{slot}.json"
    doc=dict(train=stamp_train,valid=stamp_valid,rows=len(data),validation_rows=len(valid),
             fixed=default.tolist(),slot=slot,phase=phase)
    if info.exists():
        for k,v in doc.items():assert get(info)[k]==v
    else:report(info,dict(**doc,seconds=clock(device)-start))
    return design,data,valid,default,tagdir,stamp_train


def fit_policies(slot,data,valid,default,folder,stamp_train,agenda=POLICY):
    methods=list(agenda)
    random.Random(51343+slot).shuffle(methods)
    seed=SEEDS[slot]+30000
    policies={k:{}for k in COSTS}
    for kind in methods:
        f=folder/f"{kind}{slot}.pt"
        m=f.with_suffix(".json")
        if m.is_file():
            q=get(m)
            assert q['bank']==stamp_train and q['file']==stamp(f)
            states=old_state(f,"cpu")
        else:
            purge()
            print("begin",slot,kind,flush=True)
            net,stats,states=fit(kind,data,seed,lr=POLICY_LR,limit=POLICY_TIME,
                                 steps=POLICY_STEPS,factory=Paired,loss_fn=loss)
            h=snapshot(f,states)
            del net
            report(m,dict(bank=stamp_train,stats=stats,file=h))
            print("done",slot,kind,flush=True)
        for tick in COSTS:
            net=Paired(kind)
            net.load_state_dict(states[tick])
            policies[tick][kind]=net.to(data.device).eval()
        del states
    for tick in COSTS:
        result=assess(valid,default,policies[tick])
        f=folder/f"held_{slot}_{tick}.json"
        if not f.exists():report(f,result)
    return policies


@torch.no_grad()
def old_evaluation(panel,readers,design,default,policies):
    all_scores={}
    for name,l,o,y,t in panel:
        common=shared(o,t,l)
        info=counterfactual_law(design,common)
        code=common[:,69].long()
        plan={k:choices(p,default,code,info)for k,p in policies.items()}
        for r,reader in readers.items():
            L=paired(reader,o,y,t,l)
            denom=cost(y[:,0],0.).double().sum()
            for k,idx in plan.items():
                bucket=all_scores.setdefault(k,{}).setdefault(r,{}).setdefault(name,{})
                values={j:v.double().sum() for j,v in (
                    ("Uniform",L.mean(1)),("Privileged",L.min(1).values))}
                for j,v in idx.items():values[j]=L.gather(1,v[:,None]).double().sum()
                for j,z in values.items():
                    bucket[j]=bucket.get(j,0.)+torch.stack([z,denom])
    return {k:{r:{n:{q:v.tolist()for q,v in t.items()}for n,t in s.items()}
               for r,s in z.items()}for k,z in all_scores.items()}


def develop(root,slot,old,source,device="cuda"):
    readers={}
    for k in ("SingleHead","Bridge"):
        net=build(k)
        file=source/"base"/f"{k}_{SEEDS[slot]-20000}.pt"
        net.load_state_dict(old_state(file,"cpu"))
        readers[k]=net.to(device).eval()
    panel=old_data(old,device)
    d,data,valid,default,folder,h=setup(root,slot,readers["SingleHead"],
                                      "pretest",2,device,16,96,3)
    policies=fit_policies(slot,data,valid,default,folder,h)
    report(root/f"assess{slot}.json",old_evaluation(panel,readers,d,default,policies))


def train(root,slot,sources,names,device="cuda"):
    for method in names:
        for tick in COSTS:
            tag=f"{method}_{tick}"
            reader=restored(sources,method,slot,tick,device)
            d,data,valid,default,folder,h=setup(root,slot,reader,tag,5,device)
            fit_policies(slot,data,valid,default,folder,h)
            del reader,d,data,valid,default
            purge()


if __name__=="__main__":
    configure()
    dest,slot,prev=Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3])
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    wait_lane(prev,slot)
    if sys.argv[4]=="develop":develop(dest,slot,sys.argv[5],Path(sys.argv[6]))
    else:
        assert sys.argv[4]=="confirm"
        train(dest,slot,Path(sys.argv[5]),sys.argv[6:])
    print("end",slot,flush=True)
