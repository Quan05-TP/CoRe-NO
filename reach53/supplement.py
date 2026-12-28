"""Auxiliary comparisons, separated from both primary selection and labels."""
from pathlib import Path
import sys
import random
import numpy as np
import torch
from . import protocol as p
from .actions import (collect,counterfactual_law,loss,paired_labels,
                      fixed)
from .archive import get,stamp,put
from .auxiliary import PolicyControl,CHOOSER,READOUT
from .budget import configure,fit,digest,clock,purge
from .decision import Design
from .evaluate import await_fit
from .geometry import ACTIVE
from .graph import Forward
from .measure import decision_input
from .policy_fit import POLICY_LR,POLICY_TIME,POLICY_STEPS,restored
from .predict import (BATCH,bundle,packaged,fields,record,already,store,verified)
from .schedule import (compare,train,snapshot,validate_record,seal_search,search_schedule,
                       label,SEEDS)
from .small import old_state


def rebuild(root,slot,base,trained,reader,tick,device):
    """Rebuild the source counterfactual bank, require byte equality."""
    tag=f"{reader}_{tick}"
    meta=trained/tag/f"source{slot}.json"
    src=get(meta)
    start=clock(device)
    model=restored(base,reader,slot,tick,device)
    design=Design().to(device)
    data=paired_labels(model,design,collect(5,slot,device,16,128,4),device)
    if digest(data)!=src["train"]:raise ValueError(("policy bank mismatch",tag,slot))
    assert len(data)==src["rows"] and fixed(data).tolist()==src["fixed"]
    folder=root/tag
    folder.mkdir(exist_ok=True,parents=True)
    log=folder/f"source{slot}.json"
    if log.exists():assert get(log)["input"]==stamp(meta)
    else:put(log,dict(input=stamp(meta),seconds=clock(device)-start,bank=src["train"]))
    return data,folder,src["train"]


def optimize(root,slot,base,trained,reader,tick,device):
    data,folder,code=rebuild(root,slot,base,trained,reader,tick,device)
    agenda=list(CHOOSER)
    random.Random(51343+slot).shuffle(agenda)
    for kind in agenda:
        path=folder/f"{kind}{slot}.pt"
        f=path.with_suffix(".json")
        old=get(trained/f"{reader}_{tick}"/f"Paired{slot}.json")
        if not f.is_file():
            purge()
            net,stats,states=fit(kind,data,p.SEEDS[slot]+30000,lr=POLICY_LR,limit=POLICY_TIME,
                                 steps=POLICY_STEPS,factory=PolicyControl,loss_fn=loss)
            put(f,dict(bank=code,stats=stats,file=snapshot(path,states)))
            del net,states
        a=get(f)
        validate_record(a,kind,p.SEEDS[slot]+30000,POLICY_LR,POLICY_TIME,POLICY_STEPS)
        assert a["bank"]==old["bank"]==code
        assert a["stats"]["draw"]==old["stats"]["draw"]
        assert a["file"]==stamp(path)
        print("policy",slot,reader,tick,kind,flush=True)


def control(folder,slot,tick,device):
    out={}
    keys={}
    for k in CHOOSER:
        f=folder/f"{k}{slot}.pt"
        assert stamp(f)==get(f.with_suffix(".json"))["file"]
        net=PolicyControl(k)
        net.load_state_dict(old_state(f,"cpu")[tick])
        out[k]=net.to(device).eval()
        keys[k]=stamp(f)
    return out,keys


@torch.no_grad()
def pick(x,t,items,design,device):
    rows=[]
    for layout in ACTIVE:
        common=torch.tensor(decision_input(x,t,layout),device=device)
        info=torch.cat([counterfactual_law(design,q)for q in common.split(BATCH)])
        code=common[:,69].long()
        scores=[]
        for method in CHOOSER:
            net=items[method]
            z=torch.cat([net(a,b)for a,b in zip(code.split(512),info.split(512))])
            if not torch.isfinite(z).all():raise ArithmeticError("non-finite policy")
            scores.append(z.argmax(1))
        rows.append(torch.stack(scores))
    return torch.stack(rows,1).cpu().numpy().astype("u1")


def infer(dest,slot,inputs,device):
    cache={n:bundle(inputs,n)for n in p.NAMES}
    design=Design().to(device)
    # The supplemental acquisition comparison is only on RelayPlain.
    for tick in p.MILESTONES:
        q,w=control(dest/f"{p.NOMINEE}_{tick}",slot,tick,device)
        for panel,(x,t,source)in cache.items():
            meta=dest/panel/f"order_{slot}_{tick}.json"
            if already(meta,source):
                assert get(meta)["weights"]==w
                continue
            a=clock(device)
            orders=pick(x,t,q,design,device)
            store(meta,source,dict(actions=orders),policies=list(CHOOSER),
                  weights=w,seconds=clock(device)-a)
        del q
    del design
    packed={n:packaged(x,t,n,device)for n,(x,t,_)in cache.items()}
    for method in READOUT:
        _,w=record(dest,dest,method,slot)
        for tick in p.MILESTONES:
            a=clock(device)
            model=Forward(restored(dest,method,slot,tick,device),False)
            elapsed=clock(device)-a
            for panel,(x,t,source)in cache.items():
                meta=dest/panel/f"{method}_{slot}_{tick}.json"
                if already(meta,source):
                    assert get(meta)["weights"]==w
                    continue
                values,seconds=fields(model,packed[panel],len(x),device)
                store(meta,source,values,slot=slot,tick=tick,weights=w,setup=elapsed,
                      seconds=seconds,batch=BATCH,rows=len(x)*len(p.CELLS))
                elapsed=0.
            del model
        print("predicted",slot,method,flush=True)


def run(dest,slot,prior,inputs,base,trained):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    print("waiting",slot,flush=True)
    await_fit(prior/f"lane{slot}.log",slot)
    compare(dest,slot,READOUT,base)
    # Independent of the selected readout rates. Run while the other
    # tuning tasks finish. Four of eight slots have no tuning work.
    for tick in p.MILESTONES:
        optimize(dest,slot,base,trained,p.NOMINEE,tick,"cuda")
    purge()
    train(dest,slot,READOUT,base)
    purge()
    infer(dest,slot,inputs,"cuda")
    print("end",slot,flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    run(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
