"""Equal accepted-CUDA-time experiments. Each job uses a single source fold and layout."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import sys
import time
import os
import torch
import numpy as np
from torch import nn
from evolve import clockfit,net
from pathway.train import objective
from . import inputs,modes
from .inputs import FOLDS,LAYOUTS,mask,sha
PRIMARY=("full","FNO","ConvGRU")
CHECKS=("static","single","blind","direct")
MAIN=("H9","Target")
BUDGETS=(12,48,192)


def plan():
    for cap in (48,12,192):
        for where in MAIN:
            for task in FOLDS:
                for name in PRIMARY:
                    yield (task,where,name,cap,384)
    for where in MAIN:
        for task in FOLDS:
            for name in CHECKS:
                yield (task,where,name,48,384)
    for where in LAYOUTS:
        if where in MAIN:
            continue
        for task in FOLDS:
            for name in PRIMARY:
                yield (task,where,name,48,384)
    for task in FOLDS:
        for name in PRIMARY:
            yield (task,"Target",name,48,192)


def key(job,slot):
    return ".".join(str(a) for a in (*job,slot))


def unpack(x):
    data=x.flatten(1)
    return data[:,:75].reshape(-1,5,15),data[:,75:275].reshape(-1,2,100)


class Learner(nn.Module):
    def __init__(self,name,xy):
        super().__init__()
        self.register_buffer("xy",torch.as_tensor(xy,dtype=torch.long))
        self.name=name
        if name in modes.VARIANTS:
            self.op=modes.ModalOperator(name)
        else:
            m=mask(xy)
            self.register_buffer("sites",torch.as_tensor(np.flatnonzero(m),dtype=torch.long))
            self.op=net.build(name,m)
            self.gain=nn.Parameter(torch.zeros(()))

    def forward(self,x):
        z,prior=unpack(x)
        if self.name in modes.VARIANTS:
            return self.op(z,self.xy,prior)[0]
        grid=x.new_zeros(len(x),5,400)
        grid.index_copy_(2,self.sites,z)
        return prior+self.gain*self.op(grid.reshape(-1,5,20,20))


def pins(base,job):
    t,where=job[:2]
    return {p.name:sha(p) for p in (Path(__file__), Path(inputs.__file__), Path(modes.__file__),
            Path(clockfit.__file__),Path(net.__file__),base/"cache"/f"{t}.{where}.npz")}


def train(base,job,slot):
    t,where,name,cap,size=job
    stem=key(job,slot)
    folder=base/"models"
    folder.mkdir(exist_ok=True,parents=True)
    pt,receipt=folder/(stem+".pt"),folder/(stem+".json")
    hashes=pins(base,job)
    if receipt.exists():
        old=json.loads(receipt.read_bytes())
        if old["pins"]!=hashes or old["sha256"]!=sha(pt) or old["job"]!=list(job):
            raise ValueError("incompatible restart "+stem)
        return
    start=time.monotonic()
    print("start",stem,flush=True)
    with np.load(base/"cache"/f"{t}.{where}.npz") as d:
        xy=d["xy"]
        x,y,v,w=[torch.as_tensor(d[k],device="cuda") for k in ("x","y","v","w")]
    if (len(x),len(v))!=(384,48):
        raise ValueError("inventory")
    if size==192:
        x,y=x[::2].contiguous(),y[::2].contiguous()
    spec=SimpleNamespace(ARMS=(name,),build=lambda a,m:Learner(a,xy))
    with patch.multiple(clockfit,net=spec,_loss=objective,_rmse=objective):
        model,h,info=clockfit.fit(name,x,y,v,w,mask(xy),slot,cap=float(cap))
    with torch.no_grad():
        initial=float(objective(unpack(v)[1],w))
        selected=int(info["best_step"]) if info["best_rmse"]<initial else 0
    partial=pt.with_suffix(".pt.part")
    torch.save(model.state_dict(),partial)
    partial.replace(pt)
    info.pop("learning_rates",None)
    info.update(job=job,pins=hashes,sha256=sha(pt),prior_loss=initial,
                selected_step=selected, validation=h,elapsed=time.monotonic()-start,
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    q=receipt.with_suffix(".json.part")
    q.write_text(json.dumps(info,allow_nan=False))
    q.replace(receipt)
    print("done",stem,info["steps"],selected,round(info["elapsed"],2),flush=True)


def setup(slot):
    if slot not in range(8) or torch.cuda.device_count()!=1:
        raise ValueError("one GPU per worker")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def run(base,slot):
    setup(slot)
    jobs=list(plan())
    assert len(set(jobs))==len(jobs)==123
    # Stagger arm order but give every seed the same experiments.
    for j in range(0,len(jobs),3):
        batch=jobs[j:j+3]
        for k in range(3):
            train(base,batch[(slot+k)%3],slot)
    print("TRAIN COMPLETE",slot,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]))
