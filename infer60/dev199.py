"""H199 development check on finite difference data. No public answers."""
from pathlib import Path
import sys,torch,numpy as np
from . import base194 as base,engine199 as m,report150 as r
from .registry import ar,table,save
from .report69 import archive


def run(root,home,i,*options):
    base.d.data.b.timecheck()
    tic=lambda:base.d.data.b.clock("cuda")
    h,q,answer=base.get(home,i)
    start=tic()
    out,info=m.solve(h,q,128,*options)
    sec=tic()-start
    y,law,clock=answer()
    rows=base.metrics(out,y,m.VIEW,base.d.CASES[i])
    get=lambda k:info[...,m.INFO.index(k)]
    coeff=info[:,0,-m.F:][:,:8]
    diff=(coeff-law).square().sum(1).sqrt()
    for row in rows:
        row.update(seconds=sec,law_med=float(diff.median()),law_max=float(diff.max()),
                   clock=int((torch.where(get("choose")>.5,get("new_age"),get("age"))==clock).sum()),moves=int(get("choose").sum()),err=float(get("new_error").median()),schur=float(get("schur").max()),
                   **{k:float(get(k).median())for k in ("held","mismatch","noise","trust","risk","retained")})
    if i==7:assert min(t["mean"]for t in rows)>.025-1.e-10
    table(root/f"rows{i}.csv",rows)
    print("dev",i,rows[0],flush=True)
    print("end",i,flush=True)


def summary(root,home,tag="199"):
    rows=[v for j in range(8) for v in r.read(root/f"rows{j}.csv")]
    assert len(rows)==len(m.VIEW)*8
    for p in base.d.CASES:
        u=[v for v in rows if v["panel"]==p]
        a=u[0]
        print(p,*(round(float(a[k]),6) for k in ("shape","full","moves","clock","err","held","seconds")),
              min((float(t["shape"]),t["method"])for t in u))
    table(root/"data.csv",rows)
    archive(home,root,["data.csv"],"pack"+tag+"_")


if __name__=="__main__":
    folder,path,i,*args=sys.argv[1:]
    if i=="summary":summary(Path(folder),Path(path),*args)
    else:run(Path(folder),Path(path),int(i),*[f(v) for f,v in zip((int,float,int,int,float,int),args)])
