"""Decompose H60 on the seven *already opened* H53 panels only."""
from pathlib import Path
import sys
import torch
import numpy as np
from reach53.budget import configure
from reach53.gradient import instruments
from .fit import check,model
from reach53.frontier_train import restore
from .diagnostic import refetch,HISTORY,centered,norm
from .registry import CTRL,SOLVER,PRIMARY,table


def ray(y,x):
    gain=(y*x).mean(-1)/np.maximum((x*x).mean(-1),1.e-36)
    return np.maximum(0.,gain[:,None])*x


def stats(y,x):
    true=norm(y).sum()
    err=norm(y-x)
    mag=norm(x)
    cos=(x*y).mean(1)/(mag*norm(y)).clip(min=1.e-35)
    scale=(y*x).sum()/max(1.e-35,(x*x).sum())
    return dict(error=err.sum()/true,amp=mag.sum()/true,flat=(mag<1.e-12).mean(),
             useful=(err<norm(y)).mean(),cos=(cos*norm(y)).sum()/true,scale=scale,
             oracle=norm(y-ray(y,x)).sum()/true)


@torch.no_grad()
def run(home,dest,slot):
    configure()
    rows=[]
    for tick in ("time","fixed"):
        _,p=check(home/SOLVER,slot,PRIMARY)
        net=restore(model(PRIMARY),p,tick,"cpu")
        _,p=check(home/CTRL,slot,"Gradient")
        old=restore(model("Gradient"),p,tick,"cpu")
        for name in HISTORY:
            _,v,y=refetch(home,name)
            target=centered(y)
            result=[]
            for t in torch.tensor(v[2,:,0],dtype=torch.float32).split(128):
                z=net.path(t)
                plane,*metric=instruments(t,net.base.banks)
                result.append(torch.stack((old(t),z["anchor"],plane,z["candidate"]*z["unit"],
                       z["proposal"]*z["unit"],z["estimate"]*z["unit"]),1))
            arr=centered(torch.cat(result).double().numpy())
            for h,k in enumerate(("Gradient","Anchor","Plane","Generator","Mix","Resolve")):
                rows.append(dict(slot=slot,panel=name,tick=tick,stage=k,**stats(target,arr[:,h])))
            print("complete",slot,tick,name,flush=True)
    table(dest/f"old{slot}.csv",rows)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[3]),Path(sys.argv[1]),int(sys.argv[2]))
