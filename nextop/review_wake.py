"""Compare the two fixed schedules on the same objects and eight seeds."""
from pathlib import Path
import argparse
import csv
import json
import hashlib

import numpy as np

from .wake_check import SEEDS
from .audit import require


def load(folder):
    f = Path(folder)
    score = json.loads((f/'scores.json').read_bytes())
    index = (f/'commit.json').read_bytes()
    require(hashlib.sha256(index).hexdigest()==score['commit'],'wrong forecast commit')
    jobs = score['records']
    assigned = set()
    for slot,token in json.loads(index).items():
        body = (f/slot/'forecasts.json').read_bytes()
        require(hashlib.sha256(body).hexdigest()==token,'changed forecast record')
        for key,row in json.loads(body)['records'].items():
            require(key not in assigned and {k:v for k,v in jobs[key].items() if k!='errors'}==row,
                    'record mismatch')
            assigned.add(key)
    require(assigned==set(jobs),'incomplete records')
    return jobs


def paired(jobs,task,primary,control,steps):
    def matrix(arm):
        rows = [jobs[f"{task}.{arm}.{SEEDS[0] if arm=='FlowRidge' else seed}"] for seed in SEEDS]
        require(all(r['steps']==(0 if arm=='FlowRidge' else steps) and
                    r['input']==rows[0]['input'] for r in rows),'different schedule or panel')
        return np.asarray([r['errors'] for r in rows]),rows[0]['input']
    a,p = matrix(primary)
    b,q = matrix(control)
    require(p==q and a.shape==b.shape and np.isfinite(a+b).all() and b.mean()>0,'unpaired')
    rng = np.random.default_rng(39)
    bs = []
    for _ in range(50):
        i = rng.integers(0,len(a),(200,len(a),1))
        j = rng.integers(0,a.shape[1],(200,1,a.shape[1]))
        bs.extend(1-a[i,j].mean((1,2))/b[i,j].mean((1,2)))
    lo,hi = np.quantile(bs,[.025,.975])
    return dict(task=task,steps=steps,primary=primary,control=control,
                primary_rmse=a.mean(),control_rmse=b.mean(),gain=1-a.mean()/b.mean(),
                lo=lo,hi=hi,seed_wins=int((a.mean(1)<b.mean(1)).sum()),
                object_wins=int((a.mean(0)<b.mean(0)).sum()),objects=a.shape[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('short','long','out'):
        p.add_argument('--'+n,required=True,type=Path)
    args = p.parse_args()
    rows = []
    for steps,dir_ in [(2048,args.short),(8192,args.long)]:
        jobs = load(dir_)
        for a,b in [('Flow','FlowRidge'),('Tether','FlowRidge'),('Tether','Flow')]:
            rows.append(paired(jobs,'AR',a,b,steps))
        if steps==2048:
            rows.append(paired(jobs,'AR','Tether','Clip',steps))
            rows.append(paired(jobs,'CY','Propagate','Flow',steps))
            rows.append(paired(jobs,'CY','Tether','Clip',steps))
    with args.out.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
