"""Summarize budgets for a verified experiment. No test data needed."""
from pathlib import Path
import numpy as np
from . import seal,formal,protocol as P
from .ranges import read

def dist(a):
    return dict(min=float(np.min(a)),max=float(np.max(a)),median=float(np.median(a)),
                mean=float(np.mean(a)),sum=float(np.sum(a)))

def compute(root):
    rows=[]
    policy=[]
    pool={}
    group={}
    for stage in seal.STAGES:
        for key,j in formal.listjobs(stage).items():
            m=seal.doc(root/f"weights/{stage}/{key}.json")
            v=seal.doc(root/f"pred/{stage}/{key}.json")
            accepted=next(k for k in m["checks"]if k[0]==m["chosen"])
            row={k:m[k]for k in ("stage","mode","layout","arm","seed","slot","params","prework","cap",
                                  "funding","updates","steps","chosen","dev","peak","cal_seconds","cal_n")}
            row.update(inference=v["seconds"],inference_and_checks=v["full"],chosen_seconds=accepted[1],
                       accepted=m["checks"][-1][1],count=len(m["checks"]),source=sum(m["counts"]["fit"]),
                       validation=sum(m["counts"]["dev"]),fixed_seconds=next(k[1]for k in m["checks"]if k[0]==P.FIXED))
            rows.append(row)
        values=[r for r in rows if r["stage"]==stage]
        pool[stage]={k:dist([r[k]for r in values])for k in ("funding","cap","accepted","inference",
                    "updates","steps","chosen","count","peak","cal_seconds","fixed_seconds","chosen_seconds")}
        for arm in sorted(set(r["arm"]for r in values)):
            f=[r for r in values if r["arm"]==arm]
            group[stage+"/"+arm]={k:dist([r[k]for r in f])for k in ("params","funding","updates","steps",
               "chosen","inference","peak","cal_seconds","fixed_seconds","chosen_seconds")}
    for mode in seal.POLICIES:
        for slot in range(8):
            rec=seal.doc(root/f"weights/policy/{mode}_{slot}.json")
            pred=seal.doc(root/f"pred/policy/{mode}_{slot}.json")
            policy.append(dict(mode=mode,slot=slot,seed=rec["seed"],training_count=rec["n"],
                regress=rec["seconds"],latency=pred["latency"],
                proxy_wall=sum(d["funding"]for d in rec["records"].values()),
                proxy_eval=sum(d["survey"]for d in rec["records"].values())))
    classic=[]
    for f in sorted((root/"pred"/"classical").glob("*.json")):
        r=seal.doc(f)
        classic.append({k:r[k]for k in ("method","mode","layout","seconds")})
    return dict(pool=pool,groups=group,neural=rows,policy=policy,analytic=classic)
