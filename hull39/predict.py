"""Development check with matched training and previously disclosed H29 responses."""
import csv,time,gc
import numpy as np
import torch
from aperture32 import train as T,gaussian as G,data as D
from . import nonlinear as N

SEEDS=(394003,394009,394027)
PANELS=("Wave-Layer","Wave-Gauss","Periodic","DevitoIn","DevitoOut","RollH","RollV")


def layouts(folder):
    plans=N.schedules(folder,True)
    # Aim to match changes in channel/position cost at random.
    # Select the *same* number of nonpilot changes and sites.
    for m in (4,8):
        ids=plans["equal"+str(m)]
        missing=np.setdiff1d(D.FIXED,ids)
        rng=np.random.default_rng(390190+m)
        keep=np.setdiff1d(D.FIXED,missing)
        rows=D.GRID
        old=set(map(tuple,rows[keep,:2]))
        moved=np.setdiff1d(ids,D.FIXED)
        new=set(map(tuple,rows[moved,:2]))-old
        assert len(new)+len(old)==20
        # Preserve the number of sites and the exact set of removed
        # readings as well as additions from old vs new locations.
        bysite={}
        for j in range(len(rows)):
            if j not in D.FIXED:bysite.setdefault(tuple(rows[j,:2]),[]).append(j)
        for rep in range(2):
            choices=[]
            available=sorted(set(bysite)-old)
            count=[]
            for point in sorted(new):
                n=sum(tuple(rows[j,:2])==point for j in moved)
                options=[point for point in available if len(bysite[point])>=n]
                pt=options[int(rng.integers(len(options)))]
                available.remove(pt)
                choices.extend(rng.choice(bysite[pt],n,replace=False))
                count.append(n)
            extra=[j for point in sorted(old)for j in bysite.get(point,())]
            choices.extend(rng.choice(extra,m-sum(count),replace=False))
            a=np.r_[keep,np.array(choices,int)]
            assert len(np.unique(a))==75 and len(np.unique(rows[a,:2],axis=0))==20
            assert len(np.setdiff1d(a,D.FIXED))==m and set(D.START)<=set(a)
            plans["random"+str(m)+str(rep)]=a
    return plans


def run(root,out,seeds=SEEDS,cap=14.,steps=4096,batch=24):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    sets=layouts(out)
    names=list(sets)
    bank=T.source(root)
    tests=T.testset(root)
    assert tuple(k for s,k,_,_ in tests if s=="Eval")[-7:]==PANELS
    save=out/"predict"
    save.mkdir(exist_ok=True)
    rows=[]
    for i,seed in enumerate(seeds):
        draws=set()
        for label in names[3*i:]+names[:3*i]:
            f=save/(str(seed)+"_"+label+".csv")
            ix=sets[label]
            if f.exists():
                with f.open()as stream:result=list(csv.DictReader(stream))
                assert len(result)==50 and all(q["schedule"]==" ".join(map(str,ix))and
                    int(q["seed"])==seed and q["layout"]==label and
                    int(q["batch"])==batch and float(q["limit"])==cap and
                    int(q["fixed"])==steps for q in result)
                rows.extend(result)
                draws.add(result[0]["draw"])
                continue
            data=T.select(bank,ix)
            start=time.perf_counter()
            model,stat,states=T.fit("Regress",data,seed,ix,steps=steps,cap=cap,batch=batch)
            elapsed=time.perf_counter()-start
            result=[]
            for b,m in states.items():
                model.load_state_dict(m)
                t,s=stat["used"][b]
                for split,k,r,v in T.evaluate(model,ix,tests):
                    result.append(dict(layout=label,seed=seed,clock=b,split=split,panel=k,
                           seconds=s,steps=t,both=elapsed,parameters=stat["parameters"],
                           draw=stat["draw"],batch=batch,limit=cap,fixed=steps,
                           schedule=" ".join(map(str,ix)),**r))
            assert len(result)==50
            print("fit",seed,label,round(elapsed,1),*[round(r["skill"],2)
                  for r in result if r["clock"]=="fixed"][-7:],flush=True)
            G.save(f,result)
            rows+=result
            draws.add(stat["draw"])
            del model,states,data,m
            gc.collect()
            torch.cuda.empty_cache()
        assert len(draws)==1
    assert len(rows)==len(sets)*len(seeds)*50
    G.save(out/"regress.csv",rows)
