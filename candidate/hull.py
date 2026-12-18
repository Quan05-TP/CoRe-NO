"""Post-score bounds on any truth-assisted convex mixture of eight paths.

The output is a diagnostic of support and cannot be used to choose a predictor.
"""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from . import score
from evolve import panel


def simplex(w):
    order = w.sort(dim=-1, descending=True).values
    ranks = torch.arange(1, w.size(-1)+1, dtype=w.dtype, device=w.device)
    shift = ((order.cumsum(-1)-1)/ranks).amax(-1,keepdim=True)
    x = (w-shift).clamp_min(0.)
    return x/x.sum(-1,keepdim=True)


def bounds(v, y, w, steps=384):
    # RMS distance is a convex norm. Any feasible weights give an upper bound.
    # Any unit vector gives a lower bound by projecting all vertices onto it.
    z = (v-y[:,None])*(y.size(-1)**-.5)
    g = z@z.transpose(-1,-2)
    g = g/g.diagonal(dim1=-1,dim2=-2).sum(-1)[:,None,None].clamp_min(1.e-50)
    x = w/w.sum(-1, keepdim=True)
    q = x
    for j in range(steps):
        nxt = simplex(q-(g@q.unsqueeze(-1)).squeeze(-1))
        q, x = nxt+(j/(j+3.))*(nxt-x), nxt
    def witness(a):
        r = (z*a[:,:,None]).sum(1)
        err = torch.linalg.vector_norm(r,dim=1)
        support = ((r[:,None]*z).sum(2)).amin(1)
        return (support/err.clamp_min(1.e-40)).clamp_min(0.),err
    # Also check the actual point and a uniform mixture for numerical safety.
    rows = [witness(a) for a in (x,w/w.sum(-1,keepdim=True),torch.ones_like(x)/x.size(-1))]
    return torch.stack([r[0] for r in rows]).amax(0),torch.stack([r[1] for r in rows]).amin(0)


@torch.no_grad()
def run(base,slot,pin):
    if slot not in score.SLOTS or torch.cuda.device_count()!=1 or score.seal(base)!=pin:
        raise ValueError("unsealed inventory or invalid device")
    cases=[]
    tags=[]
    for t in score.query.TASKS:
        f,m=score.receipt(base,t,slot)
        raw=base/"labels"/(t+".test.npz")
        if json.loads((raw.with_name(t+".source.json")).read_bytes())["splits"]["test"]["sha256"]!=panel.sha(raw):
            raise ValueError(t)
        with np.load(raw) as a, np.load(f) as b:
            y=a["y"].astype(float)
            for arm in ("NewBranch","PlusBranch","PlusNoProbe"):
                for kind in ("Initial","Updated"):
                    h=arm+kind
                    x,w=b[h+"_p"],b[h+"_w"]
                    for metric in ("field","change"):
                        def project(z):
                            return (z.reshape(*z.shape[:-2],200) if metric=="field" else
                                    np.pad(z[...,1,:]-z[...,0,:],[(0,0)]*(z.ndim-2)+[(0,100)])*np.sqrt(2.))
                        cases.append((project(x),project(y),w))
                        tags.append((t,arm,kind,metric,len(x),m["weights"][arm]["selected_step"]))
    inputs=[torch.as_tensor(np.concatenate(v),device="cuda",dtype=torch.float64) for v in zip(*cases)]
    lo,hi = (v.cpu().numpy() for v in bounds(*inputs,steps=768))
    if not np.isfinite([lo,hi]).all() or (lo>hi+1.e-10).any():
        raise ValueError("invalid bounds")
    i=0
    rows=[]
    for t,arm,kind,metric,n,selected in tags:
        record = dict(task=t,arm=arm,kind=kind,metric=metric,seed=slot,
                      lower=lo[i:i+n].mean(),upper=hi[i:i+n].mean())
        rows.append(record)
        if kind==("Updated" if selected else "Initial"):
            rows.append({**record,"kind":"Selected"})
        i+=n
    score.table(base/f"hull{slot}.csv",rows)
    print("complete",slot)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
