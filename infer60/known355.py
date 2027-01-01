"""Inference for the three paired (seen-medium) operators, before any test score."""
from pathlib import Path
import sys,csv,time
import numpy as np
import torch
from . import formal354 as a
from .linear348 import load,spec,filt,resize,right,expand,warm
from .registry import ar,save,table
from .project349 import View,frame,prox
from .mesh303 import tick
from .modes352 import ROOT as CACHE
from .report69 import archive
ROOT="known355a"
LOCK="ef4ba0e0bd0060206cfcf4b71c1cdd66be87be5964fde9b98357a4c4d78bee60"
NAMES=("Direct","Ridge","Long","Sparse")
def cache(home,m,s="joined"):
    if s=="joined":x=torch.cat([load(home,m,k,"x")for k in ("test","digit")])
    else:x=load(home,m,s,"x")
    t=tick()
    pack=frame(home,m)
    v=View(pack,1e-8)
    u=v.measure(x)
    base=next(prox(v,u,True,0.,(256,)))[1]
    w=View(pack,1e-10)
    hw=w.measure(x)
    shrunk=next(prox(w,hw,True,.001,(64,)))[1]
    h=View(pack,1e-12)
    high=h.measure(x)
    weak=h.back(high,False)
    residual=w.back(hw-v.latent(base)@w.G,False)
    f=torch.stack([base,shrunk,weak,residual],1).reshape(-1,4,128,128).half()
    coarse=View(pack,1e-6)
    hu=coarse.measure(x)
    G=torch.stack([coarse.G,v.G])
    rhs=torch.stack([hu-v.latent(base)@coarse.G,u-v.latent(base)@v.G],1)
    elapsed=tick()-t
    return (f,v.variance(),u,G,rhs,torch.empty(len(f),0,device=f.device)),(weak.clamp(0,1),base,shrunk),elapsed,x

def traditional(home,m,x):
    train=load(home,m,"train","x").double()
    y=load(home,m,"train","y").double()
    start=tick()
    l,Q=spec(train@train.T)
    t=tick()
    r=(0.,1e-14,1e-14)[m]
    direct=(((x.double()@train.T@Q)*filt(l,r))@Q.T@y).float().clamp(0,1)
    elapsed=tick()-t
    return direct,t-start,elapsed

def restore(root,r):
    p=root/r["file"]
    assert ar.stamp(p)==r["sha"]
    net=a.Adaptive(r["kind"]).cuda()
    with np.load(p,allow_pickle=False)as z:
        net.load_state_dict({k:torch.from_numpy(z[k]).cuda()for k in z.files},strict=True)
    return net.eval()
def budget(home):
    f=home/a.ROOT/"sealed.json"
    assert ar.stamp(f)==LOCK
    p=f.parent/"budget.csv"
    assert ar.stamp(p)==ar.get(f)["hash"]
    with p.open()as h:rows=list(csv.DictReader(h))
    assert len(rows)==len(a.SEEDS)*len(a.KINDS)*2
    return rows

@torch.no_grad()
def work(root,home,i):
    a.a.settings()
    tic=warm()
    jobs=[r for r in budget(home)if int(r["seed"])==a.SEEDS[i]]
    assert len(jobs)==2*len(a.KINDS)
    records=[]
    for m in range(3):
        d,base,cost,x=cache(home,m)
        dev,_,_,_=cache(home,m,"dev")
        ref=next(q for q in ar.get(home/CACHE/"sealed.json")["shards"]if q["m"]==m and q["fold"]==4)
        assert ar.stamp(home/CACHE/ref["path"])==ref["sha"]
        with np.load(home/CACHE/ref["path"],allow_pickle=False)as z:
            for j,k in enumerate(("f","diag","u","bank","rhs")):
                v=torch.from_numpy(z[k]).cuda()
                tol=.0005 if j==0 else .00001
                assert (dev[j]-v).abs().max().item()<=tol
        y=load(home,m,"dev","y")
        if i==m:
            direct,train_time,elapsed=traditional(home,m,x)
            name=f"fixed{m}.npz"
            sha=save(root/name,pred=torch.stack([direct,*base]).cpu().numpy())
            ar.put(root/f"cost{m}.json",dict(path=name,sha=sha,setup=train_time,seconds=elapsed,bank=cost,n=len(x)))
        for r in jobs:
            net=restore(home/a.ROOT,r)
            p=a.a.estimate(net,dev)
            err=a.a.metrics(p,y)[0]
            delta=abs(err-float(r[("lens","iso","aniso")[m]]))
            assert delta<2e-5,(r["kind"],m,delta)
            t=tick()
            out=a.a.estimate(net,d)
            secs=tick()-t
            assert out.isfinite().all()and out.shape==(550,16384)
            # Check that one-at-a-time and batched predictions agree numerically.
            one=net(*a.a.subset(d,slice(0,1))[:-1]).clamp(0,1)
            drift=(one-out[:1]).norm().item()/max(out[:1].norm().item(),1.e-7)
            assert drift<.02,drift
            name=f"{i}_{r['kind']}_{r['axis']}_{m}.npz"
            sha=save(root/name,pred=out.cpu().numpy())
            records.append(dict(slot=i,m=m,seed=a.SEEDS[i],axis=r["axis"],kind=r["kind"],
                weights=r["sha"],file=name,sha=sha,seconds=secs,bank=cost,drift=drift,delta=delta))
        print("ready",i,m,round(tick()-tic,2),flush=True)
    ar.put(root/f"slot{i}.json",dict(rows=records))
    print("end",i,tick()-tic,flush=True)

def summarize(root,home):
    rows=[v for j in range(8)for v in ar.get(root/f"slot{j}.json")["rows"]]
    assert len(rows)==len(set(q["file"]for q in rows))==480
    assert all(ar.stamp(root/q["file"])==q["sha"]for q in rows)
    fixed=[ar.get(root/f"cost{m}.json")for m in range(3)]
    assert all(ar.stamp(root/q["path"])==q["sha"]for q in fixed)
    table(root/"predictions.csv",rows)
    ar.put(root/"sealed.json",dict(fit=LOCK,ledger=ar.stamp(root/"predictions.csv"),fixed=fixed,names=NAMES))
    print("locked",ar.stamp(root/"sealed.json"))
    print("validation max",max(q["delta"]for q in rows),"batch",max(q["drift"]for q in rows))
    archive(home,root,["predictions.csv","sealed.json"],"pack355_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summarize(root,home)
    else:work(root,home,int(job))
