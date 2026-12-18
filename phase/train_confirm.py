"""Freeze the common-prior models using the original development files."""
import sys
from types import SimpleNamespace
from pathlib import Path
import json

import torch

from evolve import panel,clockfit
from . import prior,worker


def train(public,root,slot):
    root.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    clockfit.net=SimpleNamespace(ARMS=worker.ARMS,build=prior.build)
    for task in panel.TASKS:
        x,y,vx,vy,_,_,_,pins=panel.fetch(public,task)
        ts=[torch.as_tensor(a,device="cuda") for a in (x,y,vx,vy)]
        for j in range(len(worker.ARMS)):
            a=worker.ARMS[(j+slot)%len(worker.ARMS)]
            print("start",task,a,flush=True)
            m,h,meta=clockfit.fit(a,*ts,panel.MASK,slot,cap=8.)
            meta["inputs"]={k:v for k,v in pins.items() if ".test." not in k}
            meta["validation"]=h
            meta["params"]=sum(p.numel() for p in m.parameters())
            base=root/(task+"."+a+"."+str(slot))
            with open(str(base)+".pt","xb") as f:
                torch.save(m.state_dict(),f)
            meta["sha256"]=panel.sha(str(base)+".pt")
            with open(str(base)+".json","x") as f:
                json.dump(meta,f)
            print("done",task,a,meta["steps"],flush=True)


if __name__=="__main__":
    train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
