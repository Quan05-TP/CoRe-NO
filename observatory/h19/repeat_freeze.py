"""Freeze a linear predictor of every horizon and a sequence of scalar requests.

This command has no need for the blind query values or forecast targets.
The manifest identifies the data on which the decisions will be evaluated.
"""
from pathlib import Path
import sys
import numpy as np
from . import spectral_design as m
from ..h15.ranges import write,npfile,read,sha

MAIN="Conditional_Auto"
TRACES=("Last","Magnitude","Joint","Static","Uniform","Random","Standard")
BUDGETS=(16,40,75)
SOURCE=("Conditional","Diagonal","Naive","Persistence")
RHOS=("Auto",0.,1.)
AUX=("Conditional_Zero","Conditional_Direct","Conditional_Persist")
SYSTEMS=tuple(m.g.E.PINS)


def roster():
    return tuple([f"{rule}_{rho}" for rule in SOURCE for rho in RHOS]+
                 ["Conditional_"+k for k in TRACES]+list(AUX))


def initial(s,x,y):
    return dict(x=m.drift(s,x),y=m.drift(s,y),X=m.cross(s,x),Y=m.cross(s,y))


def center_name(key):
    if key in AUX:return key.split("_")[1]
    return dict(Conditional="Diagonal",Persistence="Persist",Naive="Zero",Diagonal="Diagonal")[key.split("_")[0]]


def fit(s,x,y):
    data=initial(s,x,y)
    for rule in SOURCE:
        a,c=m.moments(s,x,y,rule)
        for rho in RHOS:
            cov=m.estimate(a,c,rho)
            extra=(rule=="Conditional" and rho=="Auto")
            for policy in (("Trace",*TRACES) if extra else ("Trace",)):
                tag=rule+"_"+(str(rho) if policy=="Trace"else policy)
                plan=m.greedy(cov,policy=policy)
                data[tag+"_plan"]=plan
                data[tag+"_mix"]=np.array(cov[-1])
                for n in BUDGETS:
                    name=f"{tag}_{n}"
                    a0,frac=m.regression(cov,plan[:n])
                    data[name+"_map"]=a0
                    data[name+"_expected"]=frac
    return data


def check(data):
    if not all(np.isfinite(v).all()for v in data.values()):raise ValueError("nonfinite bank")
    for key in roster():
        if key in AUX:continue
        j=data[key+"_plan"]
        if len(j)!=75 or len(set(j))!=75 or max(j)>=m.b.D or min(j)<0:raise ValueError("budget")
        if key=="Conditional_Last" and min(j)<m.b.D-m.N:raise ValueError("last frame")
        for n in BUDGETS:
            if data[f"{key}_{n}_map"].shape!=(n,m.b.Q):raise ValueError("endpoint")
            v=data[f"{key}_{n}_expected"]
            if v.shape!=(m.b.Q,)or np.any(v< -1.e-9)or np.any(v>1.+1.e-8):raise ValueError("fraction")


def programs():
    base=Path(__file__).parent
    return {k:sha((base/k).read_bytes().replace(b"\r\n",b"\n"))for k in
            ("budget.py","grouped.py","ensembles.py","spectral_design.py","repeat_freeze.py","repeat_score.py","REPEATS.md")}


def freeze(root,out):
    if (out/"lock.json").exists():raise ValueError("sealed")
    book=m.register(root)
    files={}
    for k in SYSTEMS:
        path=out/(k+".npz")
        s,x,y=m.b.rows(root,book,k,"fit")
        if x.shape[:2]!=(80,48):raise ValueError("training groups")
        bank=fit(s,x,y)
        check(bank)
        npfile(path,**bank)
        files[k]=sha(path.read_bytes())
        print(k,files[k],bank[MAIN+"_mix"],flush=True)
    write(out/"lock.json",dict(design=m.PIN,primary=MAIN,methods=roster(),caps=BUDGETS,
                               files=files,programs=programs()))
    print("LOCK",sha((out/"lock.json").read_bytes()),flush=True)


def verify(out,pin):
    import json
    data=(out/"lock.json").read_bytes()
    if sha(data)!=pin:raise ValueError("invalid precommitment")
    d=json.loads(data)
    if d["programs"]!=programs() or d["methods"]!=list(roster()) or d["primary"]!=MAIN:raise ValueError("config")
    if d["caps"]!=list(BUDGETS) or d["design"]!=m.PIN or set(d["files"])!=set(SYSTEMS):raise ValueError("budget")
    for k,h in d["files"].items():
        path=out/(k+".npz")
        if sha(path.read_bytes())!=h:raise ValueError("modified prediction")
        check(read(path))
    return d
if __name__=="__main__":freeze(Path(sys.argv[1]),Path(sys.argv[2]))
