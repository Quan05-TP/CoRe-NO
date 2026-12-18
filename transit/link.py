"""Trajectory-level association between exterior forecasts and blind-area skill.

All tests here are descriptive and computed after scoring. An exterior gain
does not establish that the model identified the interior operator.
"""
import csv
from pathlib import Path
import sys
import numpy as np
from .verify import read


def ranks(x):
    return (x[None,:]<x[:,None]).sum(1)+.5*(x[None,:]==x[:,None]).sum(1)


def relation(x,y):
    if np.ptp(x)<1.e-10 or np.ptp(y)<1.e-10:
        return None
    return float(np.corrcoef(ranks(x),ranks(y))[0,1])


def summarize(base):
    groups={}
    lookup={}
    for row in read(base/"ids.csv"):
        lookup.setdefault(row["task"],[]).append(row["group"])
    # Probe the trained weights, including checkpoints that did not clear
    # source validation. Never attribute a random zero gate to learning.
    for r in read(base/"trained.csv"):
        key=r["task"],r["arm"]
        group=lookup[r["task"]][int(r["index"])]
        groups.setdefault(key,{}).setdefault(group,[]).append(
            [float(r[k]) for k in ("sq","energy","confidence","relative_mse")])
    inner={}
    for r in read(base/"paired.csv"):
        inner.setdefault((r["task"],r["arm"],r["group"]),[]).append(float(r["change_center"]))
    result=[]
    for (t,arm),data in groups.items():
        if len(data)!=64 or any(len(rows)!=8 for rows in data.values()):
            raise ValueError("missing probe")
        values=np.stack([np.mean(data[g],axis=0) for g in data])
        err,power,support,ratio=values.T
        ref=lambda a:np.array([np.mean(inner[t,a,g]) for g in data])
        initial,model=ref("SpectralProbe"),ref(arm)
        truth=ref("Hold")
        useful=initial-model
        # Normalize scale per trajectory using zero-motion RMSE.
        relative=useful/np.maximum(truth,1.e-8*np.mean(truth))
        skill=1.-ratio
        row=dict(task=t,arm=arm,exterior_energy_skill=1.-err.sum()/power.sum(),
                 exterior_win_count=int((skill>0).sum()),support=np.mean(support),
                 exterior_rho=relation(skill,relative),support_rho=relation(support,relative),
                 center_win_count=int((useful>0).sum()))
        for name,x in (("exterior",skill),("support",support)):
            for part,index in (("high",x>=np.median(x)),("low",x<np.median(x))):
                row[name+"_"+part+"_n"]=int(index.sum())
                row[name+"_"+part+"_gain"]=float(1-model[index].sum()/initial[index].sum()) if index.any() else None
        result.append(row)
    return result


if __name__=="__main__":
    rows=summarize(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x",newline="") as out:
        table=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
