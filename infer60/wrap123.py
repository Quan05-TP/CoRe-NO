"""Aggregate development cross validation without selecting on the reserve."""
import csv,sys,numpy as np
from pathlib import Path
from . import data122 as data,dev123 as m
from .registry import table
from .report69 import archive


def load(root,key):
    return [v for f in sorted(root.glob(key+"*.csv"))for v in csv.DictReader(open(f))]


def run(home,root):
    names=("Attenuate","Decision","NoState")
    rows=[]
    checks=[]
    for i in range(8):
        folder=home/("decision123s"+str(i) if i else "decision123a")
        raw=load(folder,"eval")
        stats=load(folder,"stat")
        assert len(raw)==len(stats)*9==(2592 if i else 7776)
        rows.extend(raw)
        checks.extend(stats)
    assert len({tuple(v[k]for k in ("slot","model","panel","arm","step","gap"))for v in rows})==len(rows)
    core=[v for v in rows if v["model"]in names]
    summaries=[]
    arms=[]
    for g in ("14","4"):
        for opt in names:
            q=[v for v in core if v["model"]==opt and v["gap"]==g]
            for step in m.m.STEPS:
                for k in m.m.TRIAL:
                    p=[v for v in q if int(v["step"])==step and v["arm"]==k]
                    assert len(p)==96
                    result=dict(gap=g,model=opt,step=step,arm=k)
                    values={}
                    for n in data.ALL:
                        b=[float(v["error"])for v in p if v["panel"]==n]
                        assert len(b)==8 and np.isfinite(b).all()
                        values[n]=np.mean(b)
                        arms.append(dict(**result,panel=n,error=values[n],sd=np.std(b,ddof=1)))
                    for key,panels in (("macro",data.ALL),("simulation",data.SIM),
                                       ("public",data.REAL+data.CHALLENGE),("extra",data.CHALLENGE)):
                        scores=[np.mean([float(v["error"])for v in p if v["panel"]in panels and int(v["slot"])==i])for i in range(8)]
                        result[key]=np.mean(scores)
                        result[key+"_sd"]=np.std(scores,ddof=1)
                    summaries.append(result)
                    if k=="Full":
                        print(g,opt,step,*[round(result[s],5)for s in ("macro","macro_sd","public","extra","simulation")])
                    if opt=="Attenuate"and step==384 and k=="Full":
                        print([(n,round(float(v),4))for n,v in values.items()])
    titles=[]
    for key,r in (("macro",summaries),("scores",rows),("diagnostics",checks),("panels",arms)):
        f=key+".csv"
        table(root/f,r)
        titles.append(f)
    archive(home,root,titles,"pack123_")


if __name__=="__main__":
    job,path=sys.argv[1:]
    run(Path(path),Path(job))
