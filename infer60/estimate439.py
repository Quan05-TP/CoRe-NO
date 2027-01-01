"""Vessel validation of residual weighting and a common data-consistent feature bank."""
from pathlib import Path
import sys,math,torch,numpy as np
from . import geo434 as g,locus435 as a,iter436 as it,smooth437 as s,resolvent438 as r
from .mesh303 import tick
from .registry import ar,save,table
from .report69 import archive
ROOT="estimate439a"
def settings(home):
    z=home/r.ROOT/"sealed.json"
    k=ar.get(z)
    assert k["source"]==ar.stamp(home/s.ROOT/"sealed.json")
    return k["pick"]
def run(root,home,i):
    t=tick()
    ref=settings(home)
    # Compare covariance assumptions conditional on the best uncorrected operator.
    # Two alternate modes for the next-best distinct travel family.
    import csv
    rows=list(csv.DictReader((home/r.ROOT/"best.csv").open()))
    rival=min((q for q in rows if q["kind"]!=ref["kind"]),key=lambda u:float(u["error"]))["kind"]
    kind=ref["kind"]if i<6 else rival
    mode=(0,1,2,3,4,5,3,5)[i]
    m=r.Joint(home,kind,mode)
    x,y=g.load(home,"val")
    x=x.flatten(1)
    b=m.rhs(y)
    shr=(0.,.0002,.00065,.0016,.004,.01,.024)
    alpha=torch.tensor(shr,device="cuda").repeat_interleave(len(x))[:,None]
    print("build",i,kind,mode,m.nspikes,round(tick()-t,2),flush=True)
    scores=[]
    for rho in (.001,.006,.028,.13):
        B=m.matrix(rho)
        for step,q in r.admm(B,b.repeat(len(shr),1),rho,alpha,(12,36,96,192)):
            e=q.reshape(len(shr),len(x),-1)-x
            err=e.norm(dim=2).div(x.norm(dim=1)).mean(1)
            assert err.isfinite().all()
            for j,sh in enumerate(shr):
                scores.append(dict(kind=kind,mode=mode,rho=rho,shrink=sh,iterations=step,error=float(err[j]),
                    resolution=float(1-B.diagonal().mean()),spikes=m.nspikes,seconds=tick()-t))
        print("check",i,rho,round(min(u["error"]for u in scores if u["rho"]==rho),6),round(tick()-t,2),flush=True)
    ar.put(root/f"r{i}.json",dict(scores=scores))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    import csv
    scores=[];top=[]
    for i in range(8):
        rows=ar.get(root/f"r{i}.json")["scores"]
        scores.extend(rows)
        out=min(rows,key=lambda q:q["error"])
        top.append(out)
        print(i,out["kind"],out["mode"],out["rho"],out["shrink"],out["iterations"],out["spikes"],round(out["error"],6))
    table(root/"validation.csv",scores)
    table(root/"best.csv",top)
    selection=min([*top,settings(home)],key=lambda q:q["error"])
    f=home/it.ROOT/"sealed.json"
    p=f.parent/"validation.csv"
    assert ar.get(f)["scores"]==ar.stamp(p)
    iters=list(csv.DictReader(p.open()))
    best=min(iters,key=lambda q:float(q["rel"]))
    print("pick",selection,best)
    ar.put(root/"sealed.json",dict(source=ar.stamp(home/r.ROOT/"sealed.json"),history=ar.stamp(f),
       scores=ar.stamp(root/"validation.csv"),pick=selection,fista=best))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["validation.csv","best.csv","sealed.json"],"pack439_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
