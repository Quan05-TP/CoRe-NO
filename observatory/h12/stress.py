"""Post-score audit of the unbounded affine diagnostic using raw pilot precision.

No fitting or layout changes. Never substitute these descriptive numbers for the
sealed benchmark. Run on a directory containing queries/ and labels/ after scoring.
"""
from pathlib import Path
import sys
import csv
import json
import numpy as np
from observatory import design
from observatory.inputs import TASKS,sha,query
from . import observe,policy,seal


def bounded_update(affine,refit,pilot,added):
    """Post-hoc sign update. Shrink toward refitted probabilities on scale shift.

    For two positive scales s and t, 2st/(s^2+t^2) is the squared
    Bhattacharyya coefficient of centered one-dimensional normals.
    A common shift or a change of units cannot affect this weight.
    The refitted sign integrates the laws conditioned on all 75 values.
    """
    s=np.std(pilot.astype(float),axis=(1,2))
    t=np.std(added.astype(float),axis=(1,2))
    r=np.divide(np.minimum(s,t),np.maximum(s,t),out=np.zeros_like(s),where=np.maximum(s,t)>0)
    overlap=(2*r/(1.+r*r))[:,None]
    return overlap*np.clip(affine,-1.,1.)+(1-overlap)*np.clip(refit,-1.,1.)


def audit(root,report):
    if sha(report/"seal.json")!=json.loads((report/"audit.json").read_bytes())["pin"]:
        raise ValueError("unsealed")
    for name,digest in (("queries",seal.PINS["queries/manifest.json"]),("labels",seal.LABELS)):
        if sha(root/name/"manifest.json")!=digest:
            raise ValueError(name)
    with (report/"acquisition.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    labels=json.loads((root/"labels/manifest.json").read_bytes())
    first,layouts,extra,pilot,ext,complete=observe._constants()
    for task in TASKS:
        x=query(root,task).astype(float)
        p=root/"labels"/(task+".test.npz")
        if sha(p)!=labels[p.name]["sha256"]:
            raise ValueError(task)
        with np.load(p,allow_pickle=False) as a:
            y=a["y"].astype(float)
        n=len(y)
        start=x[:,:,first[:,0],first[:,1]]
        _,base,weight,state=observe._reader(start,pilot)
        target=np.sign(design._center(y,n)@policy._modes())
        loss=lambda z: ((z-target)**2*weight).sum(1)
        scale=np.std(start,axis=(1,2))
        for name in policy.ARMS:
            chosen=[r for r in rows if r["task"]==task and r["policy"]==name]
            if [int(r["idx"]) for r in chosen]!=list(range(n)):
                raise ValueError("layout order")
            ids=np.array([int(r["layout"]) for r in chosen])
            affine=np.zeros_like(base)
            full=np.zeros_like(base)
            robust=np.zeros_like(base)
            ratio=np.zeros(n)
            for j in np.unique(ids):
                u=ids==j
                sites=extra[j]
                added=x[u][:,:,sites[:,0],sites[:,1]]
                ratio[u]=np.std(added,axis=(1,2))/scale[u].clip(1.e-30)
                delta,_=observe._affine(tuple(a[u] for a in state),weight[u],
                                        start[u],added,ext[j])
                affine[u]=base[u]+delta
                sites=layouts[j]
                full[u]=observe._reader(x[u][:,:,sites[:,0],sites[:,1]],complete[j])[1]
                robust[u]=bounded_update(affine[u],full[u],start[u],added)
            gain=loss(base)-loss(affine)
            k=int(np.argmin(gain))
            yield dict(task=task,policy=name,worst_idx=k,
                       pilot_std=scale[k],ratio_at_worst=ratio[k],median_ratio=np.median(ratio),
                       max_abs_prediction=abs(affine).max(),
                       pct_outside=100*(abs(affine)>1).mean(),
                       affine_gain=gain.mean(),median_gain=np.median(gain),
                       excluding_worst=np.delete(gain,k).mean(),
                       clipped_gain=(loss(base)-loss(np.clip(affine,-1.,1.))).mean(),
                       refit_gain=(loss(base)-loss(full)).mean(),
                       bounded_gain=(loss(base)-loss(robust)).mean())


if __name__=="__main__":
    rows=list(audit(Path(sys.argv[1]),Path(sys.argv[2])))
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
