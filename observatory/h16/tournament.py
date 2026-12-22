"""Paired risk comparisons. Do not count seeds as extra physical cases."""
from pathlib import Path
import numpy as np
from . import blind_protocol as B
from observatory.h15 import resample as R
REGS={"both":("both","both"),"exclusion":("flow","wave"),"original":("original","original")}
SYSTEMS=("Pressure","Thermal")
DECISIONS=("positive","mean","rmse","adjust")
def rmse(p,y):
    return np.sqrt(np.mean((p-y)**2,-1))

def library(mode,primary):
    net=B.ARMS[mode]
    other=[n for n in net if n!=primary]
    raw=[*other,*B.CLOSED]
    std=[n for n in raw if n in B.STD+B.CLOSED]
    static=[n+"/"+arm for n in B.PLANS for arm in raw]
    output=dict(all=(primary,raw),neural=(primary,other),conventional=(primary,std),
                full_budget=(primary,raw+static),
                early=("early/"+primary,["early/"+arm for arm in other]),
                early_raw=("early/"+primary,[primary]),
                fixed=(primary,[k+"/"+primary for k in B.PLANS]))
    for n in B.PLANS:output["within_"+n]=(n+"/"+primary,[n+"/"+arm for arm in raw])
    for tag in DECISIONS:
        output[tag]=(tag+"/"+primary,[tag+"/"+a for a in other]+list(B.CLOSED))
        output["effect_"+tag]=(tag+"/"+primary,[primary])
    candidates=raw+[t+"/"+a for t in DECISIONS for a in other]
    output["plus_calibration"]=(primary,candidates)
    output["margin_vs_all"]=("rmse/"+primary,candidates)
    for arm in raw:output["vs_"+arm]=(primary,[arm])
    return output

def panels(mode):
    if mode=="wave":return ("Thermal",)
    if mode=="flow":return ("Pressure","Inclusions","Discontinuous")
    return ("Pressure","Thermal","Inclusions","Discontinuous")

def competition(risks,primary,indices,blocks,reps=10000):
    stats={}
    draws={}
    for mode,table in risks.items():
        races=library(mode,primary)
        for name in panels(mode):
            ix=indices[name]
            subset={k:v[:,ix]for k,v in table.items()}
            # Both populations have independent rows conditional on a fixed
            # solver and setup. Thermal rows vary only in the driver. The
            # pressure_weights implementation preserves geometry fractions.
            result,boot=R.tournament(subset,races,"independent",blocks[ix],ix,reps)
            risk={k:v.mean(1)for k,v in subset.items()}
            ranked=sorted(risk,key=lambda k:risk[k].mean())
            raw=set(races["all"][1]+[primary])
            def summary(n):
                return dict(method=n,mean=float(risk[n].mean()),sd=float(risk[n].std(ddof=1)),
                    vs_hold=float(R.ratio(risk[n].mean(),risk["Hold"].mean())),
                    vs_reader=float(R.ratio(risk[primary].mean(),risk[n].mean())),
                    wins=int((risk[primary]<risk[n]).sum()),by_seed=risk[n].tolist())
            stats[mode+"/"+name]=dict(n=len(ix),rank=[summary(k)for k in ranked if k in raw],
                     full=[summary(k)for k in ranked],comparisons=result)
            if name in SYSTEMS:draws[mode,name]=(result,boot)
    macro={}
    for reg,modes in REGS.items():
        (a,u),(b,v)=[draws[k]for k in zip(modes,SYSTEMS)]
        macro[reg]={}
        for race in sorted(a.keys()&b.keys()):
            rows=dict(gain=float(.5*(a[race]["gain"]+b[race]["gain"])),
                      stable_systems=int(a[race]["stable"])+int(b[race]["stable"]))
            for key in ("trajectory","trajectory_seed"):
                rows[key]=R.bounds(.5*(u[race,key]+v[race,key]))
            rows["lower"]=min(rows[k][0]for k in ("trajectory","trajectory_seed"))
            rows["stable"]=bool(rows["stable_systems"]==2 and rows["lower"]>0.)
            macro[reg][race]=rows
    decision={r:bool(all(v[k]["stable"]for k in ("all","full_budget")))for r,v in macro.items()}
    return dict(primary=primary,draws=reps,tests=stats,macro=macro,verdict=decision)

def subset_meta(block):
    block=np.asarray(block)
    return dict(Pressure=np.where(block!="VariableHeat")[0],
                Thermal=np.where(block=="VariableHeat")[0],Inclusions=np.where(block=="inclusions")[0],
                Discontinuous=np.where(block=="discontinuous")[0])

def tensor(path,values,blocks):
    # Retain double precision trajectory risks. The original predictions
    # and observations are not required to reproduce the tournament.
    from observatory.h15.ranges import npfile
    npfile(path,block=blocks,methods=np.asarray(list(values)),rmse=np.stack(list(values.values())))

def restore(folder,primary,reps=10000):
    from observatory.h15.ranges import read
    risks={}
    blocks=None
    for mode in B.REGIMES:
        panel=read(Path(folder)/(mode+".npz"))
        if blocks is None:blocks=panel["block"]
        if not np.array_equal(blocks,panel["block"]):raise ValueError("group order")
        if panel["rmse"].shape!=(len(panel["methods"]),8,1000):raise ValueError("score shape")
        risks[mode]={str(k):v for k,v in zip(panel["methods"],panel["rmse"])}
    return competition(risks,primary,subset_meta(blocks),blocks,reps)
