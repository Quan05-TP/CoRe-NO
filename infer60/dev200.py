"""H200 development check on finite difference data. No public answers."""
from pathlib import Path
import sys,torch,numpy as np
from . import bases171 as old,score173 as sc,base194 as base,engine200 as m,report150 as r
from .registry import ar,table,save
from .report69 import archive


def run(root,home,i,*options):
    base.d.data.b.timecheck()
    tic=lambda:base.d.data.b.clock("cuda")
    if i<8:h,q,answer=base.get(home,i)
    else:
        p=old.PARTS[(i-8)%4]
        off=(i-8)//4
        h,q=[v[off::2]for v in old.get(home,p,14)]
    start=tic()
    out,info=m.solve(h,q,128,*options)
    sec=tic()-start
    if i<8:
        y,law,clock=answer()
        panel=base.d.CASES[i]
    else:
        y=sc.gpu(sc.truth(home,p,14)[off::2])
        law=y.new_zeros(len(h),8)
        clock=y.new_tensor([13.,14.])[None]
        panel=p+str(off)
    rows=base.metrics(out,y,m.VIEW,panel)
    get=lambda k:info[...,m.INFO.index(k)]
    coeff=info[:,0,-m.F:][:,:8]
    diff=(coeff-law).square().sum(1).sqrt()
    for row in rows:
        row.update(seconds=sec,law_med=float(diff.median()),law_max=float(diff.max()),
                   clock=int((torch.where(get("choose")>.5,get("new_age"),get("age"))==clock).sum()),moves=int(get("choose").sum()),err=float(get("new_error").median()),schur=float(get("schur").max()),
                   **{k:float(get(k).median())for k in ("held","mismatch","noise","trust","risk","retained")})
    if i==7:assert min(t["mean"]for t in rows)>.025-1.e-10
    save(root/f"out{i}.npz",pred=out.cpu().numpy(),info=info.cpu().numpy())
    table(root/f"rows{i}.csv",rows)
    print("dev",i,rows[0],flush=True)
    print("stage",i,flush=True)


def summary(root,home,tag="200"):
    rows=[v for j in range(16) for v in r.read(root/f"rows{j}.csv")]
    assert len(rows)==len(m.VIEW)*16
    for p in (*base.d.CASES,*[x+str(j)for j in (0,1)for x in old.PARTS]):
        u=[v for v in rows if v["panel"]==p]
        a=u[0]
        print(p,*(round(float(a[k]),6) for k in ("shape","full","moves","clock","err","held","seconds")),
              min((float(t["shape"]),t["method"])for t in u))
    table(root/"data.csv",rows)
    archive(home,root,["data.csv"],"pack"+tag+"_")


if __name__=="__main__":
    folder,path,i,*args=sys.argv[1:]
    if i=="summary":summary(Path(folder),Path(path),*args)
    else:
        for j in (int(i),int(i)+8):run(Path(folder),Path(path),j,*[f(v) for f,v in zip((int,float,int,int,float,int),args)])
        print('end',i,flush=True)
