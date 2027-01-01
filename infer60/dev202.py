"""H202. Development only with the original open panels."""
from pathlib import Path
import torch,numpy as np,sys
from . import bases171 as old,score173 as sc,base194 as base,linear202 as m,report150 as r
from .registry import table,save
from .report69 import archive


def cases(home,i):
    x,q,answer=base.get(home,i)
    yield i,base.d.CASES[i],x,q,lambda:answer()[0]
    p=old.PARTS[i%4]
    off=i//4
    h,q=[v[off::2]for v in old.get(home,p,14)]
    yield i+8,p+str(off),h,q,lambda:sc.gpu(sc.truth(home,p,14)[off::2])


def run(root,home,i):
    base.d.data.b.timecheck()
    tick=lambda:base.d.data.b.clock("cuda")
    for j,p,h,q,truth in cases(home,i):
        start=tick()
        z,info=m.solve(h,q,128)
        sec=tick()-start
        y=truth()
        rows=base.metrics(z,y,m.NAMES,p)
        for row in rows:row.update(seconds=sec)
        if j==7:assert min(t["mean"]for t in rows)>.025-1.e-10
        save(root/f"out{j}.npz",pred=z.cpu().numpy(),info=info.cpu().numpy())
        table(root/f"rows{j}.csv",rows)
        print("dev",j,round(sec,3),min((v["shape"],v["method"])for v in rows),flush=True)
    print("end",i,flush=True)


def summary(root,home):
    rows=[v for j in range(16) for v in r.read(root/f"rows{j}.csv")]
    assert len(rows)==len(m.NAMES)*16
    for p in (*base.d.CASES,*[x+str(j)for j in (0,1)for x in old.PARTS]):
        u=[v for v in rows if v["panel"]==p]
        print(p,*(round(float(a["shape"]),6)for a in u[::len(m.VIEW)]),
              min((float(t["shape"]),t["method"])for t in u))
    table(root/"data.csv",rows)
    archive(home,root,["data.csv"],"pack202_")


if __name__=="__main__":
    folder,path,i=sys.argv[1:]
    if i=="summary":summary(Path(folder),Path(path))
    else:run(Path(folder),Path(path),int(i))
