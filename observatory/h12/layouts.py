"""Post-hoc fixed-layout sweep. Each alternative sees 50+25 readings separately."""
from pathlib import Path
import sys
import json
import csv
import numpy as np
from . import observe,policy,seal
from observatory import design
from observatory.inputs import TASKS,query,sha


def compare(root,report):
    if sha(report/"seal.json")!=json.loads((report/"audit.json").read_bytes())["pin"]:
        raise ValueError("unsealed")
    for name,digest in (("queries",seal.PINS["queries/manifest.json"]),("labels",seal.LABELS)):
        if sha(root/name/"manifest.json")!=digest:
            raise ValueError(name)
    labels=json.loads((root/"labels/manifest.json").read_bytes())
    with (report/"acquisition.csv").open() as f:
        rows=list(csv.DictReader(f))
    first,layouts,extra,pilot,_,complete=observe._constants()
    for t in TASKS:
        x=query(root,t).astype(float)
        p=root/"labels"/(t+".test.npz")
        if sha(p)!=labels[p.name]["sha256"]:
            raise ValueError(t)
        with np.load(p,allow_pickle=False) as a:
            y=a["y"].astype(float)
        n=len(y)
        truth=design._center(y,n)
        target=np.sign(truth@policy._modes())
        start=x[:,:,first[:,0],first[:,1]]
        pred,s,w,_=observe._reader(start,pilot)
        err=lambda v: np.sqrt(((v-truth)**2).mean(1))
        sign=lambda v: (w*(v-target)**2).sum(1)
        base,base_s=err(pred),sign(s)
        choices=[r for r in rows if r["task"]==t and r["policy"]=="Active"]
        if [int(r["idx"]) for r in choices]!=list(range(n)):
            raise ValueError("order")
        active=np.array([int(r["layout"]) for r in choices])
        errors,risks=[],[]
        for k,sites in enumerate(layouts):
            a,b,_,_=observe._reader(x[:,:,sites[:,0],sites[:,1]],complete[k])
            errors.append(err(a))
            risks.append(sign(b))
        errors,risks=map(np.asarray,(errors,risks))
        for k,name in enumerate((*policy.NAMES,"Active","TruthBest")):
            at=np.arange(n)
            if name=="TruthBest":
                # Distinct per-metric oracles. Never an available action.
                e,r=errors.min(0),risks.min(0)
            elif name=="Active":
                e,r=errors[active,at],risks[active,at]
            else:
                e,r=errors[k],risks[k]
            yield dict(task=t,layout=name,
                       sites=json.dumps(extra[k].tolist()) if k<len(layouts) else "",
                       times_chosen=int((active==k).sum()) if k<len(layouts) else "",
                       center=e.mean(),gain_vs_pilot_pct=100*(1-e.mean()/base.mean()),
                       sign_gain=(base_s-r).mean(),sign_wins=int((base_s>r).sum()),
                       center_wins=int((base>e).sum()))


if __name__=="__main__":
    rows=list(compare(Path(sys.argv[1]),Path(sys.argv[2])))
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
