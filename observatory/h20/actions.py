"""Sequential and open-loop observation schedules. These use no target responses."""
from pathlib import Path
import time,sys
import numpy as np
from . import belief
from .stream import GRID,N,BUDGET,PILOT,PLANS,IDS

def plan(rule):
    r=np.asarray(GRID)
    distance=np.linalg.norm(r[:,:2]-9.5,axis=1)
    lag=-r[:,2]
    if rule=="recent":
        order=np.lexsort((np.arange(N),distance,lag))
    elif rule=="long":
        order=np.lexsort((np.arange(N),distance,-lag))
    elif rule=="strips":
        order=np.lexsort((np.arange(N),lag,distance))
    else:raise KeyError(rule)
    return np.r_[np.arange(PILOT),order[order>=PILOT][:BUDGET-PILOT]]

def as_mask(ids):
    n=len(ids)
    if ids.shape!=(n,BUDGET)or (ids[:,:PILOT]!=np.arange(PILOT)).any():raise ValueError("order")
    if ids.min()<0 or ids.max()>=N:raise ValueError("candidate")
    mask=np.zeros((n,N),bool)
    mask[np.arange(n)[:,None],ids]=True
    if not np.all(mask.sum(1)==BUDGET):raise ValueError("duplicate")
    return mask

def bank(out,name,extra):
    with np.load(out/(name+".npz"))as d:
        c,p=d["cov"],d["pi"]
    c[:,1:N,1:N]+=extra*(np.eye(N-1)+1.)
    np.linalg.cholesky(c[:,1:,1:])
    return c,p

def schedules(out,folder,x,rules,name="learned",temp=3.,extra=.03):
    folder.mkdir(exist_ok=True)
    for rule in rules:
        dest=folder/(rule+".npy")
        if dest.exists():raise FileExistsError(str(dest))
        start=time.monotonic()
        if rule in ("recent","long","strips") or rule in PLANS:
            order=plan(rule)if rule not in PLANS else IDS[rule]
            ids=np.broadcast_to(order,(len(x),BUDGET))
        elif rule=="random":
            a=np.random.default_rng(331).random((len(x),N-PILOT))
            ids=np.column_stack((np.tile(np.arange(PILOT),(len(x),1)),
                                PILOT+a.argsort(1)[:,:BUDGET-PILOT]))
        else:
            p=rule.split("_")
            cov=bank(out,name if len(p)==1 else p[0],extra)
            r=belief.evaluate(cov,x,p[-1],temp)
            ids=r["order"]
        mask=as_mask(ids)
        np.save(dest,mask)
        print(rule,len(x),len(np.unique(mask,axis=0)),round(time.monotonic()-start,3),flush=True)

def historical(out,rules):
    from .dev import R
    data=np.load(out/"historical.npz")
    x=np.vstack([data[k][:,:N]for k in R])
    schedules(out,out/"schedules",x,rules)

if __name__=="__main__":historical(Path(sys.argv[1]),sys.argv[2:])
