"""Validate paired runs and emit one row per spatial reconstruction condition."""
import argparse
import csv
import hashlib
import json
from itertools import product
from collections import defaultdict
from pathlib import Path
import numpy as np


def read_runs(paths):
    records=defaultdict(dict)
    pins={}
    cap=None
    expected={}
    for path in paths:
        if (path/'complete').read_text().strip()!='ok':
            raise ValueError('incomplete study')
        plan=json.loads((path/'plan.json').read_text())
        for name,h in plan['code'].items():
            if pins.setdefault(name,h)!=h:raise ValueError('inconsistent code')
            data=Path(__file__).with_name(name+'.py').read_bytes()
            # Initial control scripts had one extra blank line at EOF.
            valid=[data,data+b'\n'] if name in ('space_controls','space_budget') else [data]
            if h not in {hashlib.sha256(b).hexdigest() for b in valid}:
                raise ValueError('code pin mismatch '+name)
        if cap is None:cap=plan['cap']
        if cap!=plan['cap']:raise ValueError('budget mismatch')
        keys=set()
        for t,l,n,seed,arm in product(*(plan[k] for k in ('tasks','layouts','counts','seeds','arms'))):
            for k in ((0,16) if t=='AR' else (0,)):
                keys.add(((t,k,l,n,seed),arm))
        for line in (path/'rows.jsonl').read_text().splitlines():
            r=json.loads(line)
            key=tuple(r[k] for k in ('task','sites','layout','n','seed'))
            arm=r['arm']
            keys.remove((key,arm))
            if arm in records[key] or not r['within_cap'] or r['seconds']>cap:
                raise ValueError('duplicate or over budget')
            meta={k:v for k,v in r['metadata'].items() if k!='geometry_diagnostic'}
            if expected.setdefault(key,meta)!=meta:raise ValueError('different mask or sampling')
            records[key][arm]=r
        if keys:raise ValueError('missing arms')
    arms=set(next(iter(records.values())))
    for r in records.values():
        if set(r)!=arms:raise ValueError('unpaired rows')
        if 'replicate' in r:
            np.testing.assert_allclose(r['replicate']['groups'],r['adaptive']['groups'],
                                       rtol=1.e-10,atol=1.e-10)
    return records


def stats(records):
    groups=defaultdict(list)
    for k,r in sorted(records.items()):
        groups[k[:-1]].append(r)
    rng=np.random.default_rng(94221)
    for (task,sites,layout,n),rows in groups.items():
        x={a:np.array([r[a]['rmse'] for r in rows]) for a in rows[0]}
        budget='regime' in x
        main=x['regime' if budget else 'adaptive']
        seeds=len(rows)
        out=dict(task=task,sites=sites,layout=layout,n=n,seeds=seeds)
        out.update({k:float(v.mean()) for k,v in x.items()})
        idx=rng.integers(seeds,size=(10000,seeds))
        for arm in ['external320','object320','prior_stack320','stack320','geometry320','global','long']:
            if arm not in x:continue
            ctrl=x[arm]
            out[arm+'_gain']=100*(1-main.mean()/ctrl.mean())
            out[arm+'_wins']=int((main<ctrl).sum())
            draws=100*(1-main[idx].mean(1)/ctrl[idx].mean(1))
            out[arm+'_lo'],out[arm+'_hi']=np.percentile(draws,[2.5,97.5])
        for arm in ('adaptive','external320','object320','prior_stack320','regime','long','global'):
            if arm in x:
                out[arm+'_sec']=np.mean([r[arm]['seconds'] for r in rows])
        if budget:
            for a in ('external320','long','object320'):
                out[a+'_timewins']=sum(r['regime']['seconds']<=r[a]['seconds'] for r in rows)
            yield out
            continue
        ref=[r['external320'] for r in rows]
        rho=[r['rho'] for r in ref if r['rho'] is not None]
        out['rho']=np.mean(rho) if rho else None
        for k in ('low','high'):out[k]=np.mean([r[k] for r in ref])
        out['min_actual_n']=min(r['metadata']['n'] for r in ref)
        out['gap']=np.mean([r['metadata']['gap_median'] for r in ref])
        out['witness_gap']=np.mean([r['metadata']['geometry_diagnostic']['half_gap'] for r in ref])
        yield out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    records=read_runs(a.runs)
    table=list(stats(records))
    with a.out.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print(len(records),'paired cases,',len(table),'conditions')


if __name__=='__main__':
    main()
