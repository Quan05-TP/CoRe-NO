"""Paired dynamics experiment, single CUDA device per worker."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from evolve import clockfit, net, panel, run
from . import neural


ARMS = neural.ARMS+net.ARMS
EXTRAS = ("Flip","Lock","Last")
CAP = 12.
STEPS = 1024


def build(arm,mask):
    return (neural if arm in neural.ARMS else net).build(arm,mask)


def work(public,root,slot,budgets,arms):
    if torch.cuda.device_count()!=1 or slot not in panel.SEEDS:
        raise ValueError("one device per worker")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    builder = SimpleNamespace(ARMS=ARMS,build=build)
    clockfit.net = builder
    run.net = builder
    run.FIXED = STEPS
    code = {m.__name__:panel.sha(m.__file__) for m in
            (panel,net,clockfit,run,neural,neural.dispersion,run.blocks,run.lift)}
    code["worker"]=panel.sha(__file__)
    for budget in budgets:
        directory=root/budget
        for name in ("timing","pred"):
            (directory/name).mkdir(exist_ok=True,parents=True)
        for task in panel.TASKS:
            x,y,vx,vy,q,mu,sd,pins=panel.fetch(public,task)
            arrays=[torch.as_tensor(a,device="cuda") for a in (x,y,vx,vy,q)]
            spec=dict(code=code,budget=budget,inputs=pins,seed=slot)
            for i in range(len(arms)):
                arm=arms[(i+slot)%len(arms)]
                outputs=(arm,)+EXTRAS if arm=="Phase" else (arm,)
                if all(run.ready(directory,task,o,slot,spec) for o in outputs):
                    continue
                print("start",budget,task,arm,slot,flush=True)
                start=time.perf_counter()
                if budget=="time":
                    model,hist,meta=clockfit.fit(arm,*arrays[:4],panel.MASK,slot,cap=CAP)
                else:
                    stream=torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        model,hist,meta=run.fixed(arm,*arrays[:4],slot)
                    torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                meta.update(spec,validation=hist,model=arm,full_wall=time.perf_counter()-start,
                            parameters=sum(p.numel() for p in model.parameters()))
                with torch.no_grad():
                    pred=model(arrays[-1])
                    for o in outputs:
                        result,scale=pred,sd
                        if o=="Flip":
                            result=model(arrays[-1][:,[3,2,1,0,4]])
                        elif o=="Lock":
                            result=pred[:,:1].expand(-1,2,-1)
                        elif o=="Last":
                            last=q[:,[4,4,4,4,4]]
                            std=np.sqrt(np.mean(last[:,-1:,panel.MASK]**2,axis=2,keepdims=True)).clip(1.e-8)
                            result=model(torch.as_tensor(last/std[:,:,:,None],device="cuda"))
                            scale=sd*std
                        values=result.cpu().numpy()*scale+mu
                        run.write(directory,task,o,slot,values,meta)
                print("done",budget,task,arm,slot,meta["steps"],round(meta["full_wall"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("public",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("slot",type=int)
    p.add_argument("--budgets",nargs="+",choices=("time","steps"),default=["time","steps"])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    work(**vars(p.parse_args()))
