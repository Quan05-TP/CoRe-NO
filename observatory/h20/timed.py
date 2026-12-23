"""Budgeted development under both fixed timing and an update-count limit."""
import sys,time,json,os
from pathlib import Path
import torch
import numpy as np
from . import stream as S,fit,dev,dense,measure,packets as P,pilots,carrier

HISTORICAL=("Wave-Layer","Wave-Gauss","heating")
ARMS=("Full-pace-coherent","First-pace-direct","Full-pace-direct","First-pace-coherent",
      "Point-pace-coherent","Shuffle-pace-coherent","Full-pace-fixed","Full-pace-noscale",
      "Full-pace-reset","Full-pace-static","Full-pace-flat","Full-pace-sharp",
      "Full-pace-separate","Full-equal-coherent","Full-pace-phase","First-pace-phase")

def fit_one(out,seed,name,seconds,steps=200000,device="cuda",design="catalog"):
    if device=="cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    start=time.perf_counter()
    d=dense.Dense(out,carrier.fast_risk,device)
    m,r=fit.fit(out,seed,name,12,design,steps,patterns=P.masks(),make=carrier.make,
                  criterion=d,cap=seconds,start=start,device=device)
    if seconds is not None and (max(t[-1]for t in r["records"])>seconds
                  or r["selected"]>r["records"][-1][0]):raise RuntimeError("cap")
    return m,r

def execute(out,diag,root,seed,roster,seconds,steps=200000):
    root.mkdir(exist_ok=True,parents=True)
    w,n=pilots.arrays(out,"historical")
    with np.load(diag/"historical.npz")as d:
        fields={k:d[k]for k in HISTORICAL}
    x=w[:,:S.N]
    y=w[:,S.N:]
    g=np.cumsum(np.r_[0,n])
    def avg(t):return np.array([np.mean(t[i:j])for i,j in zip(g,g[1:])])
    reference=avg(pilots.rms(y))
    for name in roster:
        f=root/(name+"."+str(seed)+".json")
        if f.exists():
            v=json.loads(f.read_bytes())
            if (v["kind"],v["seed"],v["cap"],v["limit"])!=(name,seed,seconds,steps):
                raise ValueError("incompatible restart")
            continue
        m,r=fit_one(out,seed,name,seconds,steps)
        r.update(limit=steps,layout={},mechanism={})
        for i in (0,9,2,18,23,55):
            mask=np.broadcast_to(P.masks()[i],x.shape).copy()
            a=fit.score(m,x,mask)
            r["layout"][str(i)]=(100*(1-avg(pilots.rms(y-a))/reference)).round(4).tolist()
            if i in (0,9):
                for k,h in fields.items():
                    l=dev.R.index(k)
                    u=slice(g[l],g[l+1])
                    factor,amp=measure.decode(m,x[u],mask[u])
                    center=factor[:,0,m.center.cpu().numpy()]
                    np.testing.assert_allclose(center,a[u],atol=5.e-6,rtol=5.e-5)
                    inp=factor[:,:1]if m.method in ("First","Point")else factor
                    r["mechanism"][k+"_"+str(i)]=measure.test(inp,h,amp)
        stage=f.with_suffix(".part")
        stage.write_bytes((json.dumps(r,allow_nan=False)+"\n").encode())
        stage.replace(f)
        del m
        print(seed,name,r["selected"],r["steps"],round(r["wall"],2),
              np.round(np.mean(list(r["layout"].values()),0),2),flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    args=sys.argv[1:]
    keys=tuple(args[5:]) or ARMS
    with torch.cuda.stream(torch.cuda.Stream()):
        for i,seed in enumerate(map(int,args[4].split(","))):
            execute(*map(Path,args[:3]),seed,keys if i%2==0 else keys[::-1],float(args[3]))
