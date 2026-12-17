"""Additional reference draws on the selected Poisson task, same val objects."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from .block_summary import FIELDS, gains, require, validate
from .identified_run import pins, ARMS, ANCHORED

SEEDS = (8663,8669,8677,8681,8689,8693,8699,8707,8713,8719,8731,8737)


def checks(paths):
    records = defaultdict(dict)
    masks = {}
    for p in paths:
        plan = json.loads((p/'plan.json').read_text())
        a = plan['anchored']
        arms = ANCHORED if a else ARMS
        require((p/'complete').read_text().strip()=='ok' and plan['code']==pins()
                and tuple(plan['arms'])==arms and plan['cap']==60 and plan['tasks']==['PO'],
                'invalid repeat plan')
        expected = {(s,w,d,m) for s in plan['seeds'] for w in (.25,.5)
                    for d in ('fixed','complement') for m in arms}
        for line in (p/'rows.jsonl').read_text().splitlines():
            r = json.loads(line)
            task,k,w,d,n,s = (r[h] for h in FIELDS)
            key = a,w,d,s
            m = r['arm']
            require((task,k,n)==('PO',0,16) and (s,w,d,m) in expected and
                    m not in records[key], 'bad repeat key')
            expected.remove((s,w,d,m))
            validate(dict(r,exclusive=r['seconds']-r['common']),60)
            sig = r['metadata'],r['atoms'],r['common']
            require(masks.setdefault(key,sig)==sig, 'mask or compute mismatch')
            records[key][m] = r['rmse']
        require(not expected, 'incomplete panel')
    require(set(records)=={(a,w,d,s) for a in (False,True) for w in (.25,.5)
                           for d in ('fixed','complement') for s in SEEDS},'unpaired seeds')
    return records


def summary(records):
    idx = np.random.default_rng(129).integers(len(SEEDS),size=(10000,len(SEEDS)))
    for a in (False,True):
        for w in (.25,.5):
            for d in ('fixed','complement'):
                sample = [records[a,w,d,s] for s in SEEDS]
                loss = {m:np.array([r[m] for r in sample]) for m in sample[0]}
                best = min((m for m in loss if m.startswith('kernel')),key=lambda m:loss[m].mean())
                primary = 'response_bounded' if a else 'response'
                alternative = 'response_stationary' if a else 'contrast'
                prior = 'kernel_stationary' if a else 'kernel'
                r = dict(anchors=int(a),width=w,design=d,best=best,primary=primary,
                         rmse=loss[primary].mean(),best_rmse=loss[best].mean())
                gains(r,'best',loss[primary],loss[best],idx)
                gains(r,'previous',loss[primary],loss[prior],idx)
                gains(r,'alternative',loss[alternative],loss[prior],idx)
                yield r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    rows = list(summary(checks(a.runs)))
    with a.out.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
