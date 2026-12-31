"""Audit identical histories, training draws and budgets across new and old arms."""
import csv,sys,time
from pathlib import Path
import numpy as np
from . import batch141 as b, choose145 as c,common146 as cache
from .registry import ar,table,SLOTS
from .report69 import archive


def read(file):
    with file.open()as handle:return list(csv.DictReader(handle))


def verify(home,dst):
    refs={}
    results=[]
    comparisons=[]
    for step,book in [(117,b.old.m7.tune),(118,b.old.m8.tune),(145,c)]:
        root=home/book.SELECTION
        f=root/"weights.json"
        key=ar.stamp(f)
        if step!=145:assert key==b.KEYS[step]
        print("key",step,key,flush=True)
        d=ar.get(f)
        assert d["fits"]==ar.stamp(root/"fits.csv")
        data=read(root/"fits.csv")
        for r in read(root/"selected.csv"):
            family=r["arm"]
            clock=r["clock"]
            choice=d["choice"][family][clock]
            idx=choice["rate"]
            cut=str(choice["tag"])
            options=[z for z in data if z["arm"]==family and z["tag"]==cut and int(z["rate"])==idx]
            assert [v["weights"]for v in options]==choice["sha"]
            assert len(options)==8
            assert abs(np.mean([float(v["loss"])for v in options])-float(r["loss"]))<1.e-9
            if clock=="fixed":assert all(int(v["steps"])==24576 for v in options)
            if clock=="time":assert all(155<float(v["seconds"])<=162 for v in options)
            # Three identical optimizer opportunities, no test-time tuning.
            values=[z for z in data if z["arm"]==family and z["tag"]==cut]
            assert len(values)==24
            results.append(dict(stage=step,**r,
                  min_seconds=min(float(v["seconds"])for v in options),
                  max_seconds=max(float(v["seconds"])for v in options),
                  peak=max(int(v["peak"])for v in options),
                  search_seconds=sum(float(v["total"])for v in values)/8,
                  evaluation_seconds=sum(float(v["evaluation"])for v in values)/8,
                  allocated_seconds=sum(float(v["seconds"])for v in values)/8))
        for i in SLOTS:
            group=[v for v in data if int(v["slot"])==i]
            ids={(v["seed"],v["draw"],v["train"],v["valid"])for v in group}
            assert len(ids)==1
            keys=next(iter(ids))
            assert keys==refs.setdefault(i,keys)
            for r in range(3):
                fit=[v for v in group if int(v["rate"])==r and v["tag"]=="time"]
                assert len(fit)==(4 if step==145 else 6)
                assert {v["lr"]for v in fit}=={str(c.RATES[r])}
            comparisons.append(dict(stage=step,slot=i,seed=keys[0],draw=keys[1],train=keys[2],valid=keys[3],
                                    arms=len(fit),rates=3))
    assert len(refs)==8 and len(results)==48
    table(dst/"ledger.csv",results)
    table(dst/"comparisons.csv",comparisons)
    table(dst/"overlap.csv",read(home/cache.ROOT/"overlap.csv"))
    times=[]
    for p,g,a,e in cache.shards(home):
        f=cache.piece(home/cache.ROOT,p,g,a)
        r=ar.get(f.with_suffix(".json"))
        assert r["sha"]==ar.stamp(f)
        times.append(r)
    assert sum(r["end"]-r["start"]for r in times)==2720
    table(dst/"linear.csv",times)
    archive(home,dst,["selected.csv","fits.csv","weights.json","ledger.csv","comparisons.csv",
                      "overlap.csv","linear.csv"],"pack145_")


if __name__=="__main__":
    job,path,*args=sys.argv[1:]
    root,home=Path(job),Path(path)
    assert job==c.SELECTION
    if args==["wait"]:
        expected=[c.path(home,i,k,r).with_suffix(".json")for i in SLOTS for k in c.tr.ARMS for r in range(3)]
        for j in range(210):
            n=sum(v.exists()for v in expected)
            print("ready",n,flush=True)
            if n==len(expected):break
            time.sleep(15)
        else:raise TimeoutError("partial fits, selection not attempted")
        c.build(home,root)
    verify(home,root)
