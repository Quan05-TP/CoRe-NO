"""H225. Precompute the new directional candidate for all open records."""
from pathlib import Path
import sys,torch,numpy as np
from . import dev211 as d,predict223 as k
from .registry import ar,table,save
from .report69 import archive


def run(root,home,i):
    k.p.b.timecheck()
    tic=lambda:k.p.b.clock("cuda")
    rows=[]
    for j,p,h,q,fn in d.cases(home,i):
        err=[]
        t=tic()
        z,v,m=k.safe(h,q,128,err)
        sec=tic()-t
        y=fn()
        stats=d.a.base.metrics(z,y,k.NAMES,p)
        for r in stats:
            r.update(active=int((v[:,0,0]>1.).sum()),num=len(h),fail=len(err),seconds=sec)
        rows.extend(stats)
        save(root/f"out{j}.npz",pred=z.cpu().numpy(),info=v.cpu().numpy(),valid=m.cpu().numpy())
        print(p,stats[0]["shape"],stats[0]["active"],len(err),round(sec,2),flush=True)
    table(root/f"rows{i}.csv",rows)
    print("end",i,flush=True)


def seal(root,home):
    rows=[r for i in range(8)for r in d.a.report.read(root/f"rows{i}.csv")]
    assert len(rows)==24*len(k.NAMES)
    table(root/"stats.csv",rows)
    archive(home,root,["stats.csv"],"pack225_")


if __name__=="__main__":
    root,home,i=sys.argv[1:]
    if i=="summary":seal(Path(root),Path(home))
    else:run(Path(root),Path(home),int(i))
