"""Independent scan-loss replay in float64. Collapse repeated objects before resampling."""
import sys,math,numpy as np,csv
from pathlib import Path
from . import recheck455 as a,cross450 as b
from .registry import ar,table
from .report69 import archive
ROOT="audit465a"
def compute(home,root):
    old=home/b.p.ROOT
    new=home/b.c.ROOT
    audit=home/b.j.ROOT
    meta=ar.get(home/b.ROOT/"sealed.json")
    assert meta["secondary"]==ar.stamp(new/"sealed.json")
    assert meta["original"]==ar.stamp(audit/"sealed.json")
    assert ar.stamp(old/"sealed.json")==ar.get(audit/"sealed.json")["predictions"]
    rec=ar.get(audit/"source.json")["target"]
    path=audit/rec["file"]
    assert ar.stamp(path)==rec["sha"]
    y=np.load(path,mmap_mode="r",allow_pickle=False)
    methods=b.j.METHODS
    N=len(y)
    scores=np.full((2,8,3,N,3),np.nan)
    for index,base in enumerate((old,new)):
        rows=ar.get(base/"sealed.json")["records"]
        for r in rows:
            if r["budget"]!="clock"or r.get("layout","official")!="official":continue
            label=b.f.label(r["method"],r["seed"],"clock")
            p=base/(label+("_pred.npz"if index else "_official.npz"))
            assert ar.stamp(p)==r["result"if index else "sha"]
            with np.load(p,allow_pickle=False)as z:t=z["prediction"]
            idx=r["slot"]//4,methods.index(r["method"]),b.f.SEEDS.index(r["seed"])
            s=scores[idx]
            assert np.isnan(s).all()
            for i in range(0,N,100):
                v=slice(i,i+100)
                ref=(y[v].astype(np.float64)-np.array([.108,.252]))/[.045,.074]
                q=np.sqrt(np.square(t[v]-ref).mean((1,2,3)))
                s[v,:2]=q;s[v,2]=q.mean(1)
            print("recomputed",idx,round(s[:,2].mean(),6),flush=True)
    assert np.isfinite(scores).all()
    diffs=[]
    for r in csv.DictReader((home/b.ROOT/"seeds.csv").open()):
        idx=int(r["node"]),methods.index(r["method"]),b.f.SEEDS.index(int(r["seed"]))
        ref=np.array([float(r[k])for k in b.j.SCORES[:3]])
        diffs.append(np.abs(ref-scores[idx].mean(0)).max())
    assert len(diffs)==48 and max(diffs)<.000002
    info=a.read(home)
    all_=np.ones(N,bool)
    cohorts=[("scan",np.arange(N),all_),("volume",info["test"],all_),("novel",info["test"],info["novel"]),
         ("novel_support",info["shape"],~(info["geometry_train"]|info["geometry_val"]))]
    results=[];cols=[]
    for label,ids,keep in cohorts:
        v=a.reduce_groups(scores,ids,keep)
        n=v.shape[-2]
        t=np.concatenate([v,v.mean(0,keepdims=True)],0)
        avg=t.mean((2,3))
        prev=b.p.N
        try:
            b.p.N=n
            ci=b.j.bootstrap(t.transpose(0,4,1,2,3)[:,None],10000)[:,:,0]
        finally:b.p.N=prev
        for h,host in enumerate(("gpu05","gpu06","balanced")):
            basic=dict(cohort=label,node=host,n=int(keep.sum()),groups=n)
            for k,m in enumerate(methods):cols.append(dict(**basic,method=m,**dict(zip(b.j.SCORES[:3],avg[h,k]))))
            for j,measure in enumerate(b.j.SCORES[:3]):
                k=1+avg[h,1:,j].argmin()
                first=avg[h,0,j];best=avg[h,k,j];gain=best-first
                wins=int(((t[h,k,:,:,j]-t[h,0,:,:,j]).mean(1)>0).sum())
                lb,lo,hi=ci[:,h,j]
                results.append(dict(**basic,metric=measure,control=methods[k],primary=first,best=best,gain=gain,pct=100.*gain/best,
                     lo95=lo,hi95=hi,lo4=lb,seed_wins=wins))
                if h==2 and j==2:print(label,n,methods[k],np.round([first,best,100.*gain/best,lo,hi],6),wins,flush=True)
    table(root/"scores.csv",cols)
    table(root/"contrasts.csv",results)
    paths=["scores.csv","contrasts.csv"]
    ar.put(root/"sealed.json",dict(source=ar.stamp(home/b.ROOT/"sealed.json"),n_check=len(diffs),max_error=float(max(diffs)),
        scores={k:ar.stamp(root/k)for k in paths}))
    print("discrepancy",max(diffs))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*paths,"sealed.json"],"pack465_")
if __name__=="__main__":
    home=Path(sys.argv[1]);root=home/ROOT;root.mkdir(exist_ok=True)
    compute(home,root)
