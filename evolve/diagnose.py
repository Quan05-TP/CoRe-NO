"""Secondary cost and mechanism checks on sealed, scored runs."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import panel,review,assess
from chronos import report


def summarize(raw,root):
    budgets=[]
    for b in assess.BUDGETS:
        folder=root/b
        if not (folder/"scored.json").is_file():
            raise ValueError("score first")
        pin=json.loads((root/"matrix.json").read_bytes())[b]
        stamp,receipt,groups,scores=review._score(raw,folder,panel.TASKS,assess.ALL,panel.SEEDS,pin)
        arms=stamp["arms"]
        for arm in ("Wave","Set","FNO","UNet","ConvGRU"):
            receipts=[json.loads((folder/"timing"/f"{t}.{arm}.{i}.json").read_bytes())
                      for t in panel.TASKS for i in panel.SEEDS]
            row=dict(budget=b,arm=arm,fits=len(receipts),parameters=receipts[0]["parameters"])
            for key in ("steps","best_step","full_wall","seconds","attempted_seconds"):
                if key in receipts[0]:
                    a=np.array([r[key] for r in receipts])
                    row[key+"_mean"]=float(a.mean())
                    row[key+"_min"]=float(a.min())
                    row[key+"_max"]=float(a.max())
                else:
                    for suffix in ("mean","min","max"):
                        row[key+"_"+suffix]=None
            budgets.append(row)
        choices={"Wave":{"neural":["Set","FNO","UNet","ConvGRU"]},
                 "Shrink":{"neural":["Wave","Set","FNO","UNet","ConvGRU"]}}
        rows=review._rows(stamp,groups,scores,choices,10000)
        report._csv(folder/"neural.csv",rows["Wave"]+rows["Shrink"])
        table=[]
        for t in panel.TASKS:
            for k in review.METRICS:
                for i,a in enumerate(arms):
                    data=scores[t,k][i].mean(0)
                    table.append(dict(task=t,metric=k,arm=a,mean=data.mean(),p90=np.quantile(data,.9),
                                      median=np.median(data),unique=receipt["unique_predictions"][t][a]))
        report._csv(folder/"risk.csv",table)
    report._csv(root/"compute.csv",budgets)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    summarize(a.raw,a.root)
