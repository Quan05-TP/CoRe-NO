"""Seed-parallel pooled training and leave-one-system-out prediction."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import model,panels,transport

EXTRA=('Transport','Fixed','FixedTwo','Band','LogGain','LocalKernel','Unrestricted','Bootstrap')
METHODS=(*model.ARMS,*EXTRA)

NEW=(*panels.fields.TASKS,panels.PUBLIC)
HELD=(*NEW,panels.fields.UNSEEN)
SEEDS=(19,37,53,73,97,113,139,163)


def outputs(root,tag,batches,targets,arm,seed,device,cap,steps,batch,sources,visible_raw):
    print("fit",tag,arm,seed,flush=True)
    if arm in EXTRA:
        t=time.perf_counter()
        result=transport.train(sources,arm,seed)
        params=sum(x.size for x in list(result.values())+list(result.get("anchor",{}).values())
                   if isinstance(x,np.ndarray))
        cost=dict(seconds=time.perf_counter()-t,steps=0,params=params,budget=cap)
    else:
        result,cost=model.fit(batches,arm,seed,steps,batch,cap)
    if arm in model.NEURAL and cost["steps"]!=steps:
        raise RuntimeError(f"insufficient time for matched steps {cost}")
    if cost["seconds"]>cap:
        raise RuntimeError(f"exceeded cap {cost}")
    torch.save(result,root/"weights"/f"{tag}.{arm}.{seed}.pt")
    for task,(visible,shape,panel,y,w) in targets.items():
        model.sync(device)
        tick=time.perf_counter()
        if arm in ("Anchor","Second","Third","Fourth","Fifth","Sixth"):
            i=("Anchor","Second","Third","Fourth","Fifth","Sixth").index(arm)
            pred=visible_raw[task]["f"][...,i].copy()
        elif arm in EXTRA:
            pred=transport.predict(result,visible_raw[task])
        else:
            pred=model.predict(result,visible).reshape(shape).cpu().numpy()
        meta=dict(task=task,arm=arm,seed=seed,panel=panel,inference=time.perf_counter()-tick,**cost)
        if not np.isfinite(pred).all():
            raise ValueError("nonfinite prediction")
        key=f"{task}.{arm}.{seed}"
        if y is not None:
            errors=(((pred-y)**2).mean(-1)*w).sum(1)**.5
            print("val",key,cost["seconds"],float(errors.mean()),flush=True)
            meta["errors"]=errors.tolist()
            with (root/"val"/(key+".json")).open("x") as f:
                json.dump(meta,f,allow_nan=False)
        else:
            with (root/"forecast"/(key+".npz")).open("xb") as f:
                np.savez(f,pred=pred,meta=np.array(json.dumps(meta,allow_nan=False)))


def run(args):
    device=torch.device(args.device)
    torch.set_num_threads(1)
    seed=SEEDS[args.slot]
    torch.manual_seed(seed)
    if device.type=="cuda":
        assert torch.cuda.device_count()==1
        torch.backends.cuda.matmul.allow_tf32=False
    root=args.root
    for d in ("weights","forecast","val"):
        (root/d).mkdir(exist_ok=True,parents=True)
    if args.kind in ("legacy","all") and args.split=="test":
        raise ValueError("legacy uses validation only")
    domain=panels.OLD if args.kind=="legacy" else (panels.OLD+NEW if args.kind=="all" else NEW)
    raw,visible_raw={},{}
    src={}
    dest={}
    tasks=HELD if args.split=="test" else domain
    for task in tasks:
        if task in domain:
            train=panels.read(args.cache,task,"train")
            raw[task]=train
            src[task]=model.packet(train,device)
        target=panels.read(args.cache,task,args.split)
        if task in domain and set(train["group"]).intersection(target["group"]):
            raise ValueError("overlapping training objects")
        y=target.pop("y",None)
        visible_raw[task]=target
        if (y is None)!=(args.split=="test"):
            raise ValueError("label policy")
        dest[task]=(model.packet(target,device),target["f"].shape[:-1],
                    panels.panel(args.cache,task,args.split),y,target["w"])
    # Pay CUDA library initialization once. The warm-up never uses held-out data.
    dummy=dict(z=torch.randn(1024,40,device=device),w=torch.ones(1024,device=device)/1024,
               d=torch.randn(1024,5,device=device),base=torch.randn(1024,1,device=device),
               y=torch.randn(1024,1,device=device))
    model.fit(dummy,"Shared",seed,8,512,args.cap)
    for tag in (tasks if args.kind=="loo" else ["all"]):
        train=model.mixture([b for name,b in src.items() if name!=tag])
        test=dest if tag=="all" else {tag:dest[tag]}
        for arm in args.arms:
            outputs(root,tag,train,test,arm,seed,device,args.cap,args.steps,args.batch,
                    [b for k,b in raw.items() if tag!=k],visible_raw)
    print("drained",args.slot,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--slot",type=int,required=True,choices=range(8))
    parser.add_argument("--kind",choices=("pool","loo","legacy","all"),required=True)
    parser.add_argument("--split",choices=("val","test"),default="val")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--arms",nargs="+",default=METHODS,choices=METHODS)
    parser.add_argument("--steps",type=int,default=1536)
    parser.add_argument("--batch",type=int,default=8192)
    parser.add_argument("--cap",type=float,default=45.)
    run(parser.parse_args())
