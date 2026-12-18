"""Single-seed worker. Forecast code reads only the sanitized input cache."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import classical,neural,panels

SEEDS=(17,41,61,83,107,131,151,181)
BASE=classical.ARMS+neural.ARMS
now=time.perf_counter


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize()


def learn(arm,x,y,vx,vy,seed,steps,batch):
    torch.manual_seed(seed)
    device=x.device
    gen=torch.Generator(device=device).manual_seed(seed+104)
    model=neural.build(arm).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0005,
                                fused=True if device.type=="cuda" else None)
    draws=torch.randint(len(y),(steps,batch),device=device,generator=gen)
    best=None
    history=[]
    every=max(1,steps//8)
    for i in range(steps):
        if i%32==0:
            optimizer.param_groups[0]["lr"]=float(.00005+.000975*(1.+np.cos(np.pi*i/steps)))
        j=draws[i]
        optimizer.zero_grad(set_to_none=True)
        pred=model(x[j])[:,5:15,5:15].reshape(len(j),-1)
        error=(pred-y[j]).square().mean(1)
        loss=(error+1.e-5).sqrt().mean()
        loss.backward()
        optimizer.step()
        if (i+1)%every==0 or i==steps-1:
            model.eval()
            with torch.no_grad():
                a=model(vx)[:,5:15,5:15].reshape(len(vx),-1)
                val=float((a-vy).square().mean(1).sqrt().mean())
            if np.isfinite(val) and (not history or val<min(history)):
                best=copy.deepcopy(model.state_dict())
            history.append(val)
            model.train()
    if best is None:
        raise ValueError("all checkpoints nonfinite")
    model.load_state_dict(best)
    return model.eval(),history


def work(args):
    seed=SEEDS[args.slot]
    device=torch.device(args.device)
    torch.set_num_threads(1)
    if device.type=="cuda":
        assert torch.cuda.device_count()==1
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    for folder in ("forecast","weights","dev"):
        (args.out/folder).mkdir(parents=True,exist_ok=True)
    torch.manual_seed(71)
    demo=torch.rand(64,3,20,20,device=device)
    obs=torch.rand(64,100,device=device)
    learn("MLP",demo,obs,demo,obs,seed,4,32)
    for task in args.tasks:
        tr,va=[panels.read(args.cache/f"{task}.{s}.npz") for s in ("train","val")]
        path=args.cache/f"{task}.{args.split}.npz"
        visible=panels.read(path)
        if args.split=="test" and set(visible)!={"x","group"}:
            raise ValueError("invalid public inputs")
        tensor=lambda z: torch.as_tensor(z,device=device,dtype=torch.float32)
        x,y,vx,vy=[tensor(b[k]) for b in (tr,va) for k in ("x","y")]
        tx=tensor(visible["x"])
        panel=panels.digest(path)
        for arm in args.arms:
            key=f"{task}.{arm}.{seed}"
            print("start",key,flush=True)
            sync(device)
            start=now()
            history=[]
            if arm in neural.ARMS:
                m,history=learn(arm,x,y,vx,vy,seed,args.steps,args.batch)
                params=sum(p.numel() for p in m.parameters())
            elif arm in classical.ARMS:
                m=classical.fit(arm,x,y)
                params=m.params
            elif arm=='Adaptive':
                from . import adaptive
                m=adaptive.fit(x,y)
                params=m.params
            else:
                from . import response
                m=response.fit(arm,x,y,seed)
                params=m.params
            sync(device)
            seconds=now()-start
            if seconds>args.budget:
                raise RuntimeError(f"fit exceeded cap {seconds}")
            start=now()
            with torch.no_grad():
                if arm in neural.ARMS:
                    z=m(tx)[:,5:15,5:15].reshape(len(tx),100)
                else:
                    z=m.predict(tx)
                a=z.detach().cpu().numpy()
            pred=a*float(tr["scale"])+tr["mean"][panels.CORE]
            infer=now()-start
            if pred.shape!=(len(tx),100) or not np.isfinite(pred).all():
                raise ValueError("invalid forecast "+key)
            row=dict(task=task,arm=arm,seed=seed,params=int(params),seconds=seconds,inference=infer,
                     budget=args.budget,steps=args.steps if arm in neural.ARMS else 0,
                     panel=panel,validation=history)
            if args.split=="val":
                row["errors"]=np.sqrt(((a-va["y"])**2).mean(1)).tolist()
                row["mean"]=float(np.mean(row["errors"]))
                with (args.out/"dev"/(key+".json")).open("x") as f:
                    json.dump(row,f,allow_nan=False)
            else:
                if arm=="Resolve":
                    with torch.no_grad():
                        err=(m.predict(vx)-vy).square().mean(1).sqrt().cpu().tolist()
                    with (args.out/"dev"/(key+".json")).open("x") as f:
                        json.dump(dict(row,errors=err),f,allow_nan=False)
                with (args.out/"forecast"/(key+".npz")).open("xb") as f:
                    np.savez(f,pred=pred.astype("f4"),meta=np.array(json.dumps(row,allow_nan=False)))
                with (args.out/"weights"/(key+".pt")).open("xb") as f:
                    torch.save(m.state_dict() if arm in neural.ARMS else m,f)
            print("done",key,round(seconds,3),row.get("mean","sealed"),flush=True)
    print("complete",args.slot,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--slot",type=int,required=True,choices=range(8))
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--split",choices=("val","test"),default="val")
    p.add_argument("--budget",type=float,default=90.)
    p.add_argument("--tasks",nargs="+",default=panels.TASKS,choices=panels.TASKS+("RBv","WaveNext","FlowNext"))
    p.add_argument("--arms",nargs="+",default=BASE)
    work(p.parse_args())
