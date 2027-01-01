"""H222. Which errors are avoidable by the finite solver bank? Development only."""
import sys,torch,numpy as np
from pathlib import Path
from . import panel217 as p,dev212 as d
from .design80 import rms,ctr
from .registry import table,ar
from .report69 import archive


def audit(root,home):
    rows=[]
    for j,label,q,x,y in d.gather(home):
        if j==7:continue
        u,b,mask,s,ex=p.panel(q,x)
        y=ctr(y)
        mass=rms(y).sum()
        ref=x["frozen"]["pred"][:,:,0]
        dev=rms(ctr(ref))/s
        alt=x["kernel"]["pred"]
        pool=(*[v["pred"]for v in x.values()],)
        def loss(z):return rms(ctr(z)-y).sum()/mass
        def bound(z):return rms(ctr(z)-y[:,:,None]).amin(-1).sum()/mass
        rule=lambda v,k:v*(k*s/rms(ctr(v))).clamp_max(1.)[...,None]
        rmscap=(rms(y)/s).amax()
        effort=dict(n=len(q),branch_oracle=float(bound(b)),all_oracle=float(bound(torch.cat(pool,2))),
                    full_frozen=float(loss(ref)),clipped=float(loss(b[:,:,p.LEG])),
                    cap=float(rmscap),peak=float(dev.max()),over=int((dev>.9).sum()),
                    trusted=int(((dev>.9)&(u[:,:,p.LEG,0].exp()<.1)).sum()),
                    kmean=float(loss(alt[:,:,[0,25]].mean(2))),
                    wide=float(loss(alt[:,:,21])),spatial=float(loss(alt[:,:,25])),
                    flat_cap=float(loss(rule(alt[:,:,25],.45))),
                    mix=float(loss(.7*alt[:,:,25]+.3*alt[:,:,21])),
                    conservative=float(loss(.75*alt[:,:,0])))
        rows.append(dict(panel=label,**effort))
        print(label,effort["over"]," ".join("%.4g"%effort[v]for v in ("cap","full_frozen","clipped","branch_oracle","all_oracle","spatial","wide","conservative")),flush=True)
    table(root/"check.csv",rows)
    archive(home,root,["check.csv"],"pack222_")


if __name__=="__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
