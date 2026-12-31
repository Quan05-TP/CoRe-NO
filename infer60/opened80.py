"""Read the twelve *opened* H76–H79 studies, isolated from H80 tests."""
from pathlib import Path
import torch
import numpy as np
from . import score76,score77,score78,score79,develop79 as dev,inspect77 as src
from .registry import ar

H79="a29a99bced892b2659d6f1cded30ad1699eef62c6ce076afb333baf668952414"


def studies(home,gaps=(14,4),device="cuda",limit=None,choose=None):
    for mod,stage,key in [(score79,"field",H79),(score78,"field",dev.H78),
            (score77,"field",src.KEY),*((score76,a,b) for a,b in src.KEYS.items())]:
        db=mod.db
        book=mod.card(home,stage,key)[0]
        for p,d,g in db.plans(stage):
            if g not in gaps:continue
            if choose is not None and p not in choose:continue
            def get(k):
                z=db.data(home,stage,book,p,d,g,k)
                return torch.as_tensor(z[:limit],device=device)
            h,x,v,y=map(get,("history","pilot","extra","answer"))
            q=torch.cat((x,v[:,:,0]),-1)
            assert h.size(-1)==4060 and q.size(-1)==75 and y.size(-1)==16
            yield p,d,g,h,q,y


def ctr(x):return x-x.mean(-1,True)


def norm(x):return x.square().mean(-1).sqrt()


def ratios(pred,y,common=False):
    t=y[:,:,None,:]
    a=norm(ctr(pred)-ctr(t)).sum((0,1))
    b=norm(ctr(y)).sum()
    if common:return (a/b).cpu().tolist()
    e=norm(pred-t).sum((0,1))
    f=norm(y).sum()
    return (a/b).cpu().tolist(),(e/f).cpu().tolist()
