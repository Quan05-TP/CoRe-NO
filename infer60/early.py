"""Exploratory same-packet comparisons on historical or constructed worlds only."""
from pathlib import Path
import sys,time
import torch
import numpy as np
from reach53.budget import configure
from reach53 import archive as ar
from .diagnostic import (HISTORY,TAGS,load_worlds,LINEAR,pair_record,centered,norm,ALL)
from .registry import CTRL,SOLVER,MAIN,PRIMARY,table,ARMS
from .fit import check,model
from reach53.frontier_train import restore


def quick(root,dest,slot):
    configure()
    data=load_worlds(root)
    rows=[]
    for name in (PRIMARY,"Gradient","NoReject","OddGraph","MaskedFNO","DeepONet","MeanShell",
                 "Trace","AKR","Adaptive","Zero"):
        if name not in LINEAR:
            _,file=check(root/(SOLVER if name in ARMS else CTRL),slot,name)
            net=restore(model(name),file,"time","cpu")
        for p in HISTORY+TAGS:
            g=14
            _,v,y,stats=data[p,g]
            action=np.zeros(len(v),int)
            if stats is not None:
                target=stats[:,10:16].argmax(1)
                action=target.repeat(8)
            if name in LINEAR:
                d=root/"analyticProof60a"/f"{p}_{g}.npz"
                pred=ar.load(d,ar.get(d.with_suffix(".json"))["sha"])["pred"]
                value=pred[np.arange(len(v)),action,LINEAR.index(name)]
            else:
                pts=torch.tensor(v[np.arange(len(v)),action],dtype=torch.float32)
                with torch.no_grad():value=torch.cat([net(x)for x in pts.split(96)]).numpy()
            if stats is None:
                truth=centered(y)
                risk=norm(centered(value.astype("d"))-truth).sum()/norm(truth).sum()
                rows.append(dict(panel=p,seed=slot,reader=name,group="history",measure="Even",risk=risk))
            else:
                f=centered(value.astype("d")).reshape(y.shape)
                y=centered(y)
                for it,k in enumerate(("random","hidden","reveal","noise")):
                    score=norm(f[:,it]-y[:,it]).sum()/norm(y[:,it]).sum()
                    rows.append(dict(panel=p,seed=slot,reader=name,group=k,measure="separate",risk=score))
        print("complete",slot,name,flush=True)
    table(dest/f"early{slot}.csv",rows)
    print("end",slot,flush=True)


if __name__=="__main__":quick(Path(sys.argv[3]),Path(sys.argv[1]),int(sys.argv[2]))
