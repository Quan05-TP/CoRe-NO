"""H206. Development sweeps. No access to any reserved targets."""
from pathlib import Path
import torch,numpy as np,sys
from . import dev205 as a,engine206 as m
from .registry import table,save,ar
from .report69 import archive


@torch.no_grad()
def run(root,home,i,*config):
    a.p.b.timecheck()
    tick=lambda:a.p.b.clock("cuda")
    h,q,y,age=a.get(home,i)
    before=tick()
    z,t=m.solve(h,q,128,*config)
    sec=tick()-before
    stats=a.base.metrics(z,y,m.VIEW,a.d.CASES[i])
    get=lambda key:t[...,m.INFO.index(key)]
    for row in stats:
        row.update(seconds=sec,hits=int((get("age")==age).sum()),family=int(get("family").median()),
                   **{k:float(get(k).median())for k in ("hold","pair","cv","uncert","mismatch","fit")})
    save(root/f"out{i}.npz",pred=z.cpu().numpy(),info=t.cpu().numpy())
    table(root/f"rows{i}.csv",stats)
    print(i,sec,stats[0]["shape"],min((v["shape"],v["method"])for v in stats),flush=True)
    print("end",i,flush=True)


def summary(root,home,tag="206"):
    rows=[v for j in range(8)for v in a.report.read(root/f"rows{j}.csv")]
    assert len(rows)==len(m.VIEW)*8
    for k in a.d.CASES:
        g=[v for v in rows if v["panel"]==k]
        print(k,*(round(float(g[0][t]),6)for t in ("shape","hits","family","cv","uncert","seconds")),
              min((float(t["shape"]),t["method"])for t in g))
    table(root/"stats.csv",rows)
    archive(home,root,["stats.csv"],"pack"+tag+"_")


if __name__=="__main__":
    folder,home,i,*args=sys.argv[1:]
    if i=="summary":summary(Path(folder),Path(home),*args)
    else:run(Path(folder),Path(home),int(i),*[f(v)for f,v in zip((int,float,int,int),args)])
