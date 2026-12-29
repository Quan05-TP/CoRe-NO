"""Probe conditional propagation on historical records and controlled waves only."""
from pathlib import Path
import sys,time
import torch
import numpy as np
from reach53.budget import configure
from .passage import states,estimate,projection,centered,norm,plan,tt,GAP,BATCH
from .diagnostic import HISTORY,refetch
from .registry import CTRL,table
from .fit import load
from .phase_test import simulate


def variants(r,f):
    q=1.e-16
    a=centered(f.double())
    c,s=r["center"],r["spatial"]
    d=r["scale"].sqrt()
    e=norm(a-s)
    w=norm(s)/(norm(s)+d+q)
    tight=torch.where((r["upper"]<e)[:,None],c,a)
    return dict(H53=a,Median=c,Affine=centered(r["linear"]),Mixture=s,
        Profile=centered(r["mode"]),Temp=centered(r["warm"]),Replace=tight,
        Safer=projection(a,s,1.5*d),Ball=projection(a,s,d),Half=projection(a,s,.5*d),
        Ratio=a+(c-a)*w[:,None],Part=a+(c-a)*((e/(d+q)).clamp(0.,1.)[:,None]))


@torch.no_grad()
def run(dest,slot,home):
    configure()
    assert torch.cuda.device_count()==1
    net,_=load(home/CTRL,0,"Gradient","time")
    rows=[]
    for a in (0,2,3,4):
        first,full=states(GAP,a,"cuda")
        for j,panel in enumerate(tuple(HISTORY)+("free","pair","ten","driven","rough")):
            if j%4!=slot:continue
            if panel in HISTORY:
                _,v,y=refetch(home,panel)
                x=v[2,:,a]
            else:x,y=simulate(GAP,a,panel)
            result=[]
            for v in torch.as_tensor(x,device="cuda").float().split(BATCH):
                f=net(v)
                r=estimate(v[:,:75],first,full)
                preds=variants(r,f)
                keys=tuple(preds)
                z=torch.stack(list(preds.values()),1)
                assert torch.isfinite(z).all()
                result.append(z)
            z=torch.cat(result)
            truth=centered(tt(y,"cuda"))
            score=(norm(z-truth[:,None]).sum(0)/norm(truth).sum()).cpu().tolist()
            for key,s in zip(keys,score):rows.append(dict(action=a,panel=panel,method=key,score=s))
            print("complete",slot,a,panel,*np.round(score,4),flush=True)
    table(dest/f"score{slot}.csv",rows)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
