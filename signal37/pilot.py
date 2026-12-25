"""Shared synthetic regime and exterior design pilot on already released H29."""
import gc,json,time
from pathlib import Path
import numpy as np
from . import lag as L
from aperture32 import gaussian as G

REGRESSION=("fixed","cover20","cover25","Tracks","Spectral","track20","random0",
            "cover","repeat","sym","dense20","dense18","cover22")
SEEDS=(371601,371629,371653)


def designs(root):
    plans=L.read(root)
    for f in ("designs","stations","optimal","increments"):
        for k,v in json.loads(Path(__file__).with_name(f+".json").read_bytes()).items():
            plans[k]=L.ids(v)
    for k,ix in plans.items():
        assert set(L.PILOT)<=set(ix)
    assert np.array_equal(plans["mass"],plans["cover"])
    assert L.report(plans["cover"])["known"]==288
    assert L.report(plans["cover25"])["known"]==288
    return {k:v for k,v in plans.items()if k not in ("mass","TracksS")}


def geometry(root,dest):
    rows=[]
    assert L.test()
    for k,ix in designs(root).items():
        sites=L.GRID[ix]
        for mode in ("raw","square","isotropic"):
            for probes,q in (("core",L.PILOT),("all",ix)):
                links=sum(tuple(v-[0,0,1])in set(map(tuple,sites))for v in sites)
                rows.append(dict(design=k,links=links,subset=probes,mode=mode,**L.report(ix,q,mode)))
    G.save(dest,rows)


def fit(root,out,layouts=REGRESSION,seeds=SEEDS,steps=4096,cap=14.,batch=24):
    import torch
    from aperture32 import train as T
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    bank=T.source(root)
    layouts0=designs(root)
    tests=T.testset(root)
    out.mkdir(parents=True,exist_ok=True)
    for seed in seeds:
        for label in layouts:
            f=out/(str(seed)+"_"+label+".csv")
            if f.exists():continue
            print("fit",seed,label,flush=True)
            ix=layouts0[label]
            data=T.select(bank,ix)
            start=time.perf_counter()
            model,stat,states=T.fit("Regress",data,seed,ix,steps=steps,cap=cap,batch=batch)
            elapsed=time.perf_counter()-start
            report=[]
            for b,m in states.items():
                model.load_state_dict(m)
                t,s=stat["used"][b]
                for split,k,r,v in T.evaluate(model,ix,tests):
                    report.append(dict(layout=label,seed=seed,clock=b,split=split,panel=k,
                           seconds=s,steps=t,both=elapsed,parameters=stat["parameters"],draw=stat["draw"],**r))
            assert len(report)==50
            print("results",label,round(elapsed,2),*[round(r["skill"],2)
                  for r in report if r["clock"]=="fixed"][-7:],flush=True)
            G.save(f,report)
            del model,states,data
            gc.collect()
            torch.cuda.empty_cache()


def combine(folder,dest,layouts=REGRESSION,seeds=SEEDS):
    import csv
    data=[]
    for s in seeds:
        keys=set()
        for k in layouts:
            with (folder/(str(s)+"_"+k+".csv")).open()as f:
                rows=list(csv.DictReader(f))
            assert len(rows)==50
            for r in rows:
                assert int(r["seed"])==s and r["layout"]==k
                keys.add((r["parameters"],r["draw"]))
            data+=rows
        assert len(keys)==1
    G.save(dest,data)
