"""Cross-fitted propagation features. Physics and baselines see the same bank."""
from pathlib import Path
import time,sys
import numpy as np
import torch
from .project349 import LOCK,View,frame,prox
from .linear348 import load,resize,right,reduce,expand,spec,factors,warm,error
from .registry import ar,table,save
from .report69 import archive
STAGE="cache350a"
FAST=1e-10
WEAK=1e-12
def extract(v,w,x):
    u=v.measure(x)
    left=v.back(u,False)
    weak=w.back(w.measure(x),False)
    # Two feasible reconstructions, one with stronger sparsity.
    t0=next(prox(v,u,True,.0,(64,)))[1]
    t1=next(prox(v,u,True,.001,(64,)))[1]
    return torch.stack([t0,t1,left,weak],1).view(len(x),4,128,128),u
def build(pack):
    return View(pack,FAST),View(pack,WEAK)
def cache(root,home,i):
    m=i%3
    train=i<3
    s="train" if train else "dev"
    x=load(home,m,s,"x")
    y=load(home,m,s,"y")
    R=resize()
    t=reduce(y.double(),R)
    out=[]
    start=time.perf_counter()
    for j in range(4 if train else 1):
        lo,hi=(2250*j,2250*(j+1))if train else (0,len(y))
        if train:
            ids=torch.arange(len(x),device=x.device)
            sel=(ids<lo)|(ids>=hi)
            _,B,_=factors(t[sel],x[sel].double())
            l,Q=spec(B@B.T)
            pack=(B,Q,l)
        else:pack=frame(home,m)
        v,w=build(pack)
        features,u=extract(v,w,x[lo:hi])
        y0=y[lo:hi]
        diag=v.variance()
        assert torch.isfinite(features).all()
        out.append((features.half(),u,diag))
        print("fold",i,j,round(time.perf_counter()-start,2),error(features[:,0].flatten(1),y0),flush=True)
    f=torch.cat([q[0]for q in out])
    low=torch.cat([q[1]for q in out])
    support=torch.stack([q[2]for q in out])
    fn=f"m{m}_{s}.npz"
    elapsed=time.perf_counter()-start
    sha=save(root/fn,f=f.cpu().numpy(),u=low.cpu().numpy(),diag=support.cpu().numpy())
    metrics=[dict(m=m,split=s,col=c,**error(f[:,c].float().flatten(1),y))for c in range(4)]
    norms=x.double().square().mean().sqrt().item()
    return dict(sha=sha,path=fn,n=len(f),seconds=elapsed,stats=metrics,x_rms=norms)

def extra(home,i):
    # Does extra optimization alone close the gap? Full validation, same R and B.
    rows=[]
    for m in range(3):
        v=View(frame(home,m),(1.e-10,1.e-8)[i-6])
        x,y=(load(home,m,"dev",k)for k in "xy")
        u=v.measure(x)
        for a in (0.,1e-5,.0001,.0005):
            t=time.perf_counter()
            for j,p in prox(v,u,True,a,(64,256,1024)):
                metrics=error(p,y)
                rows.append(dict(m=m,r=(1.e-10,1.e-8)[i-6],step=j,alpha=a,seconds=time.perf_counter()-t,**metrics))
        print("long",m,min((r for r in rows if r["m"]==m),key=lambda r:r["mean"]),flush=True)
    return dict(long=rows)
def summary(root,home):
    docs=[ar.get(root/f"slot{i}.json")for i in range(8)]
    assert all(ar.stamp(root/r["path"])==r["sha"]for r in docs[:6])
    table(root/"quality.csv",[u for r in docs[:6]for u in r["stats"]])
    rows=[q for r in docs[6:]for q in r["long"]]
    table(root/"long.csv",rows)
    best=[min((q for q in rows if q["m"]==m),key=lambda q:q["mean"])for m in range(3)]
    print("best",best)
    print("cache seconds",[round(r["seconds"],2)for r in docs[:6]])
    ar.put(root/"sealed.json",dict(lock=LOCK,features=docs[:6],long=ar.stamp(root/"long.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["quality.csv","long.csv","sealed.json"],"pack350_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==STAGE
    if job=="summary":summary(root,home)
    else:
        t=warm()
        i=int(job)
        data=cache(root,home,i)if i<6 else extra(home,i)
        ar.put(root/f"slot{i}.json",data)
        print("end",i,round(time.perf_counter()-t,2),flush=True)
