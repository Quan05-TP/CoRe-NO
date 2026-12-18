"""Secondary audit for the relative loss and paired neural comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np

from chronos import report
from evolve import review,run,panel,motion
from . import assess,worker


NET=worker.ARMS+worker.EXTRAS


def sensitivity(raw,public,root):
    d=root/"time"
    for t in panel.TASKS:
        pins=panel.fetch(public,t)[-1]
        for arm in NET:
            for seed in panel.SEEDS:
                spec=dict(inputs=pins,budget="time",task=t,arm=arm,seed=seed)
                if not run.ready(d,t,arm,seed,spec):
                    raise ValueError("incomplete sensitivity")
                row=json.loads((d/"timing"/f"{t}.{arm}.{seed}.json").read_bytes())
                if (len(row["validation"])!=8 or not 0<row["seconds"]<=6.
                        or row["batch"]!=64 or "A800" not in row["device"]):
                    raise ValueError("incorrect budget")
    return review.freeze(raw,d,panel.TASKS,NET)


def diagnostics(raw,main,extra,digest):
    if panel.sha(extra/"time"/"seal.json")!=digest:
        raise ValueError("sensitivity seal changed")
    motion.assess=assess
    if not (main/"motion.csv").exists():
        motion.summarize(raw,main)
    pins=json.loads((main/"matrix.json").read_bytes())
    rows,compute,risk=[],[],[]
    for b in ("time","steps","relative"):
        path=extra/"time" if b=="relative" else main/b
        arms=NET if b=="relative" else assess.ALL
        pin=digest if b=="relative" else pins[b]
        stamp,receipt,groups,values=review._score(raw,path,panel.TASKS,arms,panel.SEEDS,pin)
        choices={"Phase":{"neural":[a for a in worker.ARMS if a!="Phase"],
                           "standard":["FNO","UNet","ConvGRU"],"bag":["Bag"],
                           "reverse":["Flip"],"freeze":["Lock"]}}
        table=review._rows(stamp,groups,values,choices,10000)["Phase"]
        rows.extend(dict(budget=b,**r) for r in table)
        for arm in worker.ARMS:
            meta=[json.loads(p.read_bytes()) for p in sorted((path/"timing").glob("*."+arm+".*.json"))]
            item=dict(budget=b,arm=arm,parameters=meta[0]["parameters"],fits=len(meta))
            for k in ("steps","best_step","seconds","attempted_seconds","full_wall"):
                a=[row[k] for row in meta if k in row]
                for key,fn in (("min",min),("mean",np.mean),("max",max)):
                    item[k+"_"+key]=float(fn(a)) if a else None
            compute.append(item)
        for (t,k),arr in values.items():
            for a,v in zip(stamp["arms"],arr):
                m=v.mean(0)
                risk.append(dict(budget=b,task=t,metric=k,arm=a,rmse=m.mean(),
                                 median=np.median(m),p90=np.quantile(m,.90)))
    for name,items in [("neural",rows),("compute",compute),("risk",risk)]:
        p=main/(name+".csv")
        if not p.exists():
            report._csv(p,items)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("raw","public","main","extra"):
        p.add_argument(name,type=Path)
    p.add_argument("--digest")
    a=p.parse_args()
    digest=sensitivity(a.raw,a.public,a.extra)
    print(digest,flush=True)
    if a.digest:
        if digest!=a.digest:
            raise ValueError("different digest")
        diagnostics(a.raw,a.main,a.extra,digest)
