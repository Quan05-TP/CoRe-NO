"""Numerical comparators using the same simulator banks and fixed layout."""
import json
import numpy as np
import torch
from continuum25 import numerical as N
from . import study as S
from .study import D,G


def calibration(test,device):
    # Interleave gaps, domains, widths and orientations equally within
    # each stream. Avoid allowing the highest-volume simulator to win.
    def combine(panels):
        size=min(len(x) for x,y in panels)
        parts=[]
        for x,y in panels:
            i=np.linspace(0,len(x)-1,size).round().astype(int)
            parts.append((x[i],y[i]))
        return tuple(torch.as_tensor(np.stack(q,1).reshape(-1,q[0].shape[1]),
                              dtype=torch.float32,device=device)for q in zip(*parts))
    xy={p:v for split,p,v,g in test if split in ("Cal","Width")}
    return [combine([xy[k]for k in ("Layer","Gauss")]),combine([xy["Shot"]]),
            combine([v for k,v in xy.items()if k.startswith(("Width","flow"))])]


def data(bank):
    return [(v.reshape(-1,235)[:,:75].contiguous(),v.reshape(-1,235)[:,75+D.I.CORE])
            for v in bank]


@torch.no_grad()
def assess(fn,tests,device):
    for split,k,(x,y),g in tests:
        pred=torch.cat([fn(a)for a in torch.as_tensor(x,device=device).split(512)])
        pred=pred.cpu().numpy()
        assert np.isfinite(pred).all()
        yield split,k,G.stats(y,pred),pred


@torch.no_grad()
def run(root,older,dest,device="cuda",bank=None):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True,parents=True)
    test=list(S.tests(root,older))
    train=data(S.source(root,older,device=device)if bank is None else bank)
    val=calibration(test,device)
    print("sizes",[len(x)for x,y in train],[len(x)for x,y in val],flush=True)
    mode=D.C.A.MODE
    assert mode=="Thermal1Now"
    for k,method in zip(N.NAMES,(N.ridge,N.nystrom,N.stack)):
        stamp=N.timestamp(device)
        fn=method(train,val,mode)
        t=N.timestamp(device)
        pred={}
        rows=[]
        for split,panel,info,p in assess(fn,test,device):
            pred[split+panel]=p
            rows.append(dict(model=k,split=split,panel=panel,**info))
        end=N.timestamp(device)
        info=dict(fit=t-stamp,test=end-t,device=device)
        print(k,info,*[round(float(v["skill"]),2)for v in rows if v["split"]=="Released"],flush=True)
        np.savez(dest/(k+".npz"),**pred)
        G.save(dest/(k+".csv"),rows)
        (dest/(k+".json")).write_text(json.dumps(info,indent=2)+"\n")
        del fn
