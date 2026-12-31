"""Screen frozen intervention weights on known development systems only."""
import sys,torch,time
from pathlib import Path
import numpy as np
from . import selective80 as s,design80 as d,grid80,choose_dev80
from .registry import ar,table


def run(root,source):
    rows=[]
    torch.set_num_threads(4)
    for (p,g),v in choose_dev80.rows(source,"cpu").items():
        out,meta=s.value(*[v[k]for k in grid80.LABELS])
        y=v["y"]
        delta=out-y[:,:,None]
        err=d.rms(d.ctr(delta)).sum((0,1))/d.rms(d.ctr(y)).sum()
        full=d.rms(delta).sum((0,1))/d.rms(y).sum()
        assert torch.isfinite(err).all()and torch.isfinite(full).all()
        for j,k in enumerate(s.ARMS):
            rows.append(dict(panel=p,gap=g,variant=k,error=float(err[j]),full=float(full[j]),
                use=float(meta[...,3].mean()),real=float(meta[...,4].mean())))
        if g==14:print(p," ".join("%.5f"%w for w in err[:6]),float(meta[...,3].mean()))
    table(root/"results.csv",rows)
    for gap in (14,4):
        for metric in ("error","full"):
            col=np.array([r[metric]for r in rows if r["gap"]==gap]).reshape(-1,len(s.ARMS))
            print(gap,metric," ".join("%.6f"%w for w in col.mean(0)),flush=True)
    print("end",flush=True)


if __name__=="__main__":
    job,home,source=sys.argv[1:]
    run(Path(job),Path(source))
