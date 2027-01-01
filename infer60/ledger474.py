"""Reconcile synchronized fit seconds, steps and reported preparation costs on the cluster."""
import sys,csv,numpy as np
from pathlib import Path
from .registry import ar,table
from .report69 import archive
ROOT="ledger474a"
JOBS=("vfit447a","purge456a","choose459a","shot472a")
def summarize(home,job):
    p=home/job/"sealed.json"
    digest=ar.stamp(p)
    obj=ar.get(p)
    rec=obj["records"]
    names=sorted({r["method"]for r in rec})
    assert len(rec)==len(names)*6
    seeds=sorted(set(r["seed"]for r in rec))
    assert len(seeds)==3
    for v in seeds:
        for b in ("steps","clock"):
            q=[t for t in rec if t["budget"]==b and t["seed"]==v]
            assert len({t["slot"]//4 for t in q})==1 and sorted(t["method"]for t in q)==names
    out=[]
    def sec(r):return r["seconds"]if "seconds"in r else r["elapsed"]
    for b in ("steps","clock"):
        for k in names:
            a=sorted([r for r in rec if r["method"]==k and r["budget"]==b],key=lambda r:r["seed"])
            assert len(a)==3 and len(set(t["parameters"]for t in a))==1
            lo,med,hi=np.quantile([sec(t)for t in a],[0,.5,1])
            n=[t["steps"]for t in a]
            row=dict(task=job,method=k,budget=b,parameters=a[0]["parameters"],seconds_min=lo,
                seconds_median=med,seconds_max=hi,fit_seconds_total=sum(map(sec,a)),steps_min=min(n),
                steps_median=np.median(n),steps_max=max(n),setup_median=np.median([t["setup"]for t in a]),
                inference_median=np.median([t["inference"]for t in a])if "inference"in a[0]else "",
                node0=[t["slot"]//4 for t in a].count(0),node1=[t["slot"]//4 for t in a].count(1))
            out.append(row)
            if b=="clock":
                print(job,k,int(np.median(n)),round(med,2),round(hi,2),round(row["setup_median"],2),
                     round(float(row["inference_median"]or 0),3))
    return digest,out,dict(task=job,comparisons=len(rec),methods=len(names),max_setup=max(t["setup"]for t in rec),
        total_seconds=sum(map(sec,rec)),total_updates=sum(t["steps"]for t in rec))
def run(home):
    root=home/ROOT;root.mkdir(exist_ok=True)
    source={};times=[];study=[]
    for job in JOBS:
        sha,q,z=summarize(home,job)
        source[job]=sha;times+=q;study.append(z)
    costs=ar.get(home/"bank441a"/"sealed.json")["records"]
    cost={k:sum(q["info"][k]for q in costs)for k in ("history","resolvent")}
    cost.update(setup=sum(q["setup"]for q in costs),batches=len(costs))
    print("common H441",cost,"total",sum(z["total_seconds"]for z in study))
    table(root/"methods.csv",times)
    table(root/"summary.csv",study)
    files=["methods.csv","summary.csv"]
    ar.put(root/"sealed.json",dict(files={k:ar.stamp(root/k)for k in files},source=source,common441=cost))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack474_")
if __name__=="__main__":run(Path(sys.argv[1]))
