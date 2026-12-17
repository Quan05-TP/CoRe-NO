"""Audit paired block experiments and summarize reference-seed uncertainty.

Gains are 100*(1-primary/control), using arithmetic mean grouped errors.
Intervals resample paired seeds, conditional on these validation splits.
Complement columns compare the primary estimator on complement vs fixed
under identical per-object budgets. They repeat on both design rows.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np


FAMILIES = {
    'adaptive': ('prior_stack320','global','channel','stack320','pooled320',
                 'external320','object320','adaptive'),
    'region': ('joint320','robust','region','blend','spatial'),
    'bridge': ('matched','uniform','bridge'),
    'overlap': ('object_raw','distance_raw','object_bounded','distance_bounded','overlap'),
}
COMMON = set('block_data spatial_data data study space_run observability continuation '
             'external kernel patches split space_controls'.split())
EXTRA = {'adaptive': {'block_legacy'}, 'region': {'block_run','block_model','driver_basis'},
         'overlap': {'range_run','block_range','block_bridge','block_model','driver_basis'},
         'bridge': {'bridge_run','block_bridge','block_model','driver_basis'}}
FIELDS = ('task','sites','width','design','n','seed')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule(plan, pins):
    family = plan['primary']
    require(family in FAMILIES and tuple(plan['arms']) == FAMILIES[family], 'invalid arm plan')
    require(set(plan['code']) == COMMON | EXTRA[family], 'incorrect source file list')
    for name,h in plan['code'].items():
        data = Path(__file__).with_name(name+'.py').read_bytes()
        require(pins.setdefault(name,h)==h and hashlib.sha256(data).hexdigest()==h,
                'source pin mismatch '+name)
    for k in ('tasks','counts','widths','designs','seeds'):
        require(plan[k] and len(set(plan[k]))==len(plan[k]), 'bad schedule '+k)
    require(set(plan['designs'])=={'fixed','complement'} and plan['lake_widths']==[.5],
            'unpaired designs')
    require(set(plan['widths'])<={.25,.5},'invalid block width')
    keys=set()
    for task,w,d,n,seed in product(*(plan[k] for k in ('tasks','widths','designs','counts','seeds'))):
        if task=='Lake' and w!=.5:
            continue
        for sites in ((0,16) if task=='AR' else (0,)):
            keys.update(((task,sites,w,d,n,seed),arm) for arm in plan['arms'])
    require(keys,'empty plan')
    return keys


def validate(row, cap):
    m=row['metadata']
    require(m['layout']=='block' and all(m[k]==row[k] for k in ('task','width','design','seed'))
            and m['requested']==row['n'] and m['requested_width']==row['width'],
            'row identity differs from metadata')
    n=m['n']
    labels=m['sites_per_reference']
    require(n>0 and n+m['dropped_references']==m['requested'] and len(labels)==n and
            0<min(labels)==m['min_sites'] and max(labels)==m['max_sites'] and
            sum(labels)==m['support_points']<=m['eligible_points'] and
            0<m['support_unique']<=min(sum(labels),m['eligible_unique']) and
            1.e-6<m['gap_min']<=m['gap_median']<=m['gap_max']<math.inf,
            'bad spatial inventory')
    values=np.asarray(row['groups'],dtype=float)
    require(values.ndim==1 and 0<len(values)==m['validation_groups']<=m['validation_objects']
            <=m['validation_total'] and m['validation_points']>=m['validation_objects'] and
            np.isfinite(values).all() and (values>=0).all() and row['rmse']>0 and
            math.isclose(row['rmse'],float(values.mean()),abs_tol=1.e-12,rel_tol=1.e-10),
            'group inventory or metric mismatch')
    require(row['within_cap'] is True and 0<row['seconds']<=cap,'over budget')
    if row['arm'] not in FAMILIES['adaptive']:
        require(row['steps']==320 and min(row['common'],row['exclusive'])>=0 and
                math.isclose(row['common']+row['exclusive'],row['seconds'],abs_tol=1.e-9),
                'work accounting mismatch')


def canonical(meta):
    ignored={'design','support_unique','gap_min','gap_median','gap_max'}
    out={k:v for k,v in meta.items() if k not in ignored}
    out['geometry']={k:v for k,v in meta['geometry'].items() if k!='switched'}
    return out


def read_runs(paths, primary='bridge'):
    records=defaultdict(dict)
    masks,paired,pins={},{},{}
    cap=None
    for path in paths:
        require((path/'complete').read_text().strip()=='ok','incomplete '+str(path))
        plan=json.loads((path/'plan.json').read_text())
        if cap is None:
            cap=plan['cap']
        require(0<cap<math.inf and cap==plan['cap'],'budget mismatch')
        keys=schedule(plan,pins)
        with (path/'rows.jsonl').open() as f:
            for line in f:
                row=json.loads(line)
                key=tuple(row[k] for k in FIELDS)
                arm=row['arm']
                require((key,arm) in keys and arm not in records[key], 'unexpected or duplicate row')
                keys.remove((key,arm))
                validate(row,cap)
                m=row['metadata']
                require(masks.setdefault(key,m)==m,'arm masks disagree')
                reduced=canonical(m)
                # Same geometry and populations across designs and sensor budgets.
                k=(row['task'],row['width'],row['n'],row['seed'])
                require(paired.setdefault(k,reduced)==reduced,'unpaired block or budget')
                records[key][arm]=row
        require(not keys,'missing scheduled rows')
    require(records,'no cases')
    expected=set(FAMILIES['adaptive']+FAMILIES['region'])
    if primary=='bridge' or any('bridge' in r for r in records.values()):
        expected.update(FAMILIES['bridge'])
    if primary=='overlap' or any('overlap' in r for r in records.values()):
        expected.update(FAMILIES['overlap'])
        expected.update(FAMILIES['bridge'])
    for panel in records.values():
        if 'overlap' in panel:
            for a,b in [('matched','object_raw'),('bridge','distance_raw')]:
                np.testing.assert_allclose(panel[a]['groups'],panel[b]['groups'],atol=1.e-10,rtol=1.e-10)
        require(set(panel)==expected and primary in panel,'missing paired controls')
        if 'bridge' in panel:
            for name in ('matched','uniform'):
                require(all(panel[name][k]==panel['bridge'][k]
                            for k in ('atoms','steps','bands','common')), 'bridge budget mismatch')
    return records


def gains(row, label, x, y, idx):
    row[label+'_gain']=100*(1-x.mean()/y.mean())
    row[label+'_wins']=int((x<y).sum())
    draws=100*(1-x[idx].mean(1)/y[idx].mean(1))
    row[label+'_lo'],row[label+'_hi']=np.percentile(draws,[2.5,97.5])


def stats(records, primary='bridge'):
    cells=defaultdict(dict)
    for key,panel in records.items():
        cells[key[:-1]][key[-1]]=panel
    for (task,sites,width,design,n),byseed in sorted(cells.items()):
        seeds=sorted(byseed)
        idx=np.random.default_rng(94221).integers(len(seeds),size=(10000,len(seeds)))
        rows=[byseed[s] for s in seeds]
        arms=sorted(rows[0])
        errors={a:np.array([r[a]['rmse'] for r in rows]) for a in arms}
        seconds={a:np.array([r[a]['seconds'] for r in rows]) for a in arms}
        out=dict(task=task,sites=sites,width=width,design=design,n=n,seeds=len(seeds),primary=primary)
        meta=[r[primary]['metadata'] for r in rows]
        for label,k in [('groups','validation_groups'),('objects','validation_objects'),
                        ('points','validation_points'),('actual_n','n'),
                        ('support_points','support_points'),('support_unique','support_unique')]:
            counts=[m[k] for m in meta]
            out[label]=float(np.mean(counts))
            out[label+'_min'],out[label+'_max']=min(counts),max(counts)
        out['gap']=np.mean([m['gap_median'] for m in meta])
        out.update({a:errors[a].mean() for a in arms})
        out.update({a+'_sec':seconds[a].mean() for a in arms})
        for a in arms:
            if a!=primary:
                gains(out,a,errors[primary],errors[a],idx)
                out[a+'_timewins']=int((seconds[primary]<=seconds[a]).sum())
        if 'overlap' in arms:
            for k in ('coverage','outside','max_excess'):
                out[k]=np.mean([r['distance_raw'][k] for r in rows])
        def paired(d):
            data=cells[(task,sites,width,d,n)]
            require(sorted(data)==seeds,'design seed mismatch')
            return np.array([data[s][primary]['rmse'] for s in seeds])
        gains(out,'complement',paired('complement'),paired('fixed'),idx)
        yield out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='+',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--primary',choices=('bridge','region','overlap'),default='bridge')
    args=parser.parse_args()
    records=read_runs(args.runs,args.primary)
    table=list(stats(records,args.primary))
    with args.out.open('x',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(len(records),'paired cases,',len(table),'conditions,',sum(map(len,records.values())),'rows')


if __name__=='__main__':
    main()
