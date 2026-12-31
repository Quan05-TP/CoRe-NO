"""Aggregate only development diagnostics and source ledgers on the cluster."""
from pathlib import Path
import sys,csv
import numpy as np
from scipy.stats import rankdata
from . import choose80 as sel
from .registry import ar,table,SLOTS
from .report69 import archive


def merge(files):
    return [row for f in files for row in csv.DictReader(open(f))]


def collect(home,root,key):
    assert ar.stamp(home/"selected80a/weights.json")==key
    history=merge([home/f"support80a/source{i}.csv"for i in SLOTS])
    assert sum(int(z["size"])for z in history)==786432
    motion=merge([home/f"recover80a/speed{i}_{g}.csv" for i in SLOTS for g in (14,4)])
    assert len(motion)==768
    summary=[]
    for gap in (14,4):
        group=[r for r in motion if int(r["gap"])==gap]
        def mean(k,subset):
            return np.array([float(row[k])for row in subset])
        for name in ("Travel","Bend","Null"):
            a=[row for row in group if row["mode"]==name]
            b=[row for row in group if row["mode"]=="Null"]
            v=mean("signed",a+b)
            auc=(rankdata(v)[:len(a)].sum()-.5*len(a)*(len(a)+1))/(len(a)*len(b))
            stats=dict(gap=gap,mode=name,n=len(a),direction=mean("cos",a).mean(),
                       positive=(mean("cos",a)>0).mean(),median_speed=np.median(mean("pred",a)/mean("v",a)),
                       signed=mean("signed",a).mean(),auc_vs_null=auc)
            for j,k in enumerate(("signed","even","reverse","separate")):
                stats["target_"+k]=mean("error"+str(j),a).sum()/mean("target",a).sum()
                stats["side_"+k]=mean("side"+str(j),a).sum()/mean("external",a).sum()
            summary.append(stats)
    weights=sel.ar.get(home/"selected80a/weights.json")
    assert weights["fits"]==ar.stamp(home/"selected80a/fits.csv")
    assert len(list(sel.ledger(home,sel.e.ARMS)))==1296
    scores=merge([home/f"valid80a/score{i}.csv" for i in SLOTS])
    assert len(scores)==8*14*3*12*2
    pooled=[]
    for g in (14,4):
        for arm in sorted({r["arm"]for r in scores}):
            for clock in sel.CLOCKS:
                trial=[r for r in scores if int(r["gap"])==g and r["arm"]==arm and r["clock"]==clock]
                assert len(trial)==96
                res=dict(gap=g,reader=arm,clock=clock)
                for k in ("error","full"):
                    arr=np.array([float(r[k])for r in trial]).reshape(8,12)
                    res[k]=arr.mean()
                    res[k+"_seed_sd"]=arr.mean(1).std(ddof=1)
                pooled.append(res)
    names=[]
    def add(k,z):
        table(root/(k+".csv"),z)
        names.append(k+".csv")
    add("history",history)
    add("speed",motion)
    add("signals",summary)
    add("neural",scores)
    add("macro",pooled)
    refs=dict(cost="selected80a/fits.csv",choice="selected80a/selected.csv",
              weights="selected80a/weights.json",classic="classic80b/ds.csv",dual="radius80c/dual.csv",
              sample="radius80c/demo.csv",gate="gate80a/results.csv",direct="opened80b/dev.csv",
              diagnostics="diag80a/describe.csv",holdout="chooser80b/dev0.csv",
              sector="sector80a/dev.csv",level="offset81a/development.csv",precheck="sanity81b/tests.csv")
    for k,f in refs.items():
        p=home/f
        dest=root/(k+p.suffix)
        ar.write(dest,p.read_bytes())
        names.append(dest.name)
    archive(home,root,names,"pack80_")


if __name__=="__main__":
    dest,path,key=sys.argv[1:]
    collect(Path(path),Path(dest),key)
