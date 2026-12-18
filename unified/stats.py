"""Paired, equal-task comparisons from object-level score receipts only.

    python -B -m unified.stats --folder scores --out review --tasks HX LDC \
        --arms Shared Kernel FNO --seeds 13 29 47

The test minimum is taken separately on each task after averaging objects
and seeds. It describes a conservative comparator. It is not deployable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np


BOOT = 607
BEST = 'test_minimum'


def _check(test,message):
    if not test:
        raise ValueError(message)


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _encode(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def _unique(pairs):
    obj = dict(pairs)
    _check(len(obj)==len(pairs),'duplicate field')
    return obj


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value) and value>=0


def _read(folder,tasks,arms,seeds):
    _check(all(type(x) is str and x.replace('-','').replace('_','').isalnum()
               for x in tasks+arms),'invalid task or arm')
    _check(all(type(s) is int and s>=0 for s in seeds),'invalid seed')
    for axis in (tasks,arms,seeds):
        _check(axis and len(axis)==len(set(axis)),'empty or repeated axis')
    expected = {f'{t}.{a}.{s}.json':(t,a,s) for t in tasks for a in arms for s in seeds}
    files = {p.name:p for p in folder.glob('*.*.*.json')}
    missing,foreign = expected.keys()-files.keys(),files.keys()-expected.keys()
    _check(not missing and not foreign,
           f'incomplete or foreign receipts, missing {sorted(missing)[:4]}, unexpected {sorted(foreign)[:4]}')
    data,pins,panels = {},{},{}
    for name,(task,arm,seed) in expected.items():
        p = files[name]
        _check(p.is_file() and not p.is_symlink(),'linked receipt '+name)
        raw = p.read_bytes()
        pins[name] = _digest(raw)
        r = json.loads(raw,object_pairs_hook=_unique)
        _check((r['task'],r['arm'],r['seed'])==(task,arm,seed) and type(r['seed']) is int,
               'wrong identity '+name)
        g = r['groups']
        _check(type(g) is list and g and all(type(s) is str and s.strip() for s in g)
               and len(g)==len(set(g)),'invalid or repeated groups '+name)
        _check(type(r['errors']) is list and len(r['errors'])==len(g)
               and all(map(_finite,r['errors'])),'invalid errors '+name)
        _check(type(r['panel']) is str and r['panel'].strip(),'missing panel '+name)
        _check(all(_finite(r[k]) for k in ('seconds','inference','budget')) and r['budget']>0 and
               all(type(r[k]) is int and r[k]>=0 for k in ('steps','params')),'invalid cost '+name)
        if r.get('distinct') is not None:
            _check(type(r['distinct']) is str and r['distinct'].strip(),'bad forecast digest '+name)
        spec = dict(panel=r['panel'],groups_sha256=_digest(_encode(g)),
                    objects=len(g),budget=r['budget'])
        _check(panels.setdefault(task,spec)==spec,'different panel, group order or budget '+name)
        data[task,arm,seed] = r
    return data,pins,panels


def _draw(values,seed_weights,rng):
    """Crossed bootstrap. The same repeated objects occur under every seed."""
    m,s,n = values.shape
    reps = len(seed_weights)
    result = np.empty((reps,m))
    for i in range(0,reps,128):
        count = min(reps-i,128)
        ids = rng.integers(n,size=(count,n))+n*np.arange(count)[:,None]
        weights = np.bincount(ids.ravel(),minlength=count*n).reshape(count,n)/n
        paired = np.einsum('bn,msn->bms',weights,values,optimize=False)
        result[i:i+count] = np.einsum('bms,bs->bm',paired,seed_weights[i:i+count])
    return result


def _ratio(a,b):
    return float(a/b) if b>0 else None


def _limits(draw):
    if draw is None:
        return None,None
    return tuple(map(float,np.quantile(draw,[.025,.975])))


def _gmean(x):
    with np.errstate(divide='ignore'):
        return np.exp(np.mean(np.log(x),axis=0))


def _prepare(data,tasks,arms,seeds,draws):
    weights = np.random.default_rng(BOOT).multinomial(len(seeds),np.full(len(seeds),1./len(seeds)),
                                                     size=draws)/len(seeds)
    maximum = np.zeros(draws)
    cells,costs = {},[]
    for i,t in enumerate(tasks):
        jobs = [[data[t,a,s] for s in seeds] for a in arms]
        values = np.array([[r['errors'] for r in runs] for runs in jobs],dtype=float)
        test = values.mean((1,2))
        per = values.mean(2)
        # One seed or one object supplies no estimate of between-unit variability.
        boot = _draw(values,weights,np.random.default_rng([BOOT,i+1])) if min(values.shape[1:])>1 else None
        for j,a in enumerate(arms):
            runs = jobs[j]
            hashes = [r.get('distinct') for r in runs]
            over = [max(0.,r['seconds']-r['budget']) for r in runs]
            costs.append(dict(task=t,arm=a,objects=values.shape[2],seeds=len(seeds),
                              error=float(test[j]),budget=runs[0]['budget'],
                              **{k:float(np.mean([r[k] for r in runs])) for k in
                                 ('seconds','steps','params','inference')},
                              over_budget=sum(x>0. for x in over),max_overrun_seconds=max(over),
                              distinct_predictions=len(set(hashes)) if all(hashes) else None,
                              identical_error_vectors=bool(np.all(values[j]==values[j,0]))))
            if j==0:
                continue
            point = _ratio(test[0],test[j])
            sample,scale = None,None
            if boot is not None and (boot[:,j]>0.).all() and (boot[:,0]>0.).all():
                sample = boot[:,0]/boot[:,j]
                delta = np.log(sample)-np.log(point)
                scale = float(np.std(delta,ddof=1))
                if scale>1.e-12:
                    maximum = np.maximum(maximum,np.abs(delta)/scale)
                else:
                    scale = 0.
            cells[t,a] = dict(arm=a,mean=test[j],left=test[0],ratio=point,draw=sample,scale=scale,
                              left_seed=per[0],right_seed=per[j],objects=values.shape[2],
                              object_wins=int(np.sum(values[0].mean(0)<values[j].mean(0))),
                              object_ties=int(np.sum(values[0].mean(0)==values[j].mean(0))))
    critical = float(np.quantile(maximum,.95))
    for c in cells.values():
        scale = c['scale']
        for label,sign in [('lo',-1.),('hi',1.)]:
            c[label] = None if scale is None else c['ratio']*math.exp(sign*critical*scale)
    return cells,costs,critical


def _aggregate(values,func):
    if any(x is None for x in values):
        return None
    return float(func(values))


def _tables(data,tasks,arms,seeds,draws):
    cells,costs,critical = _prepare(data,tasks,arms,seeds,draws)
    raw,comparisons,ratios = [],[],[]
    for comparison in [BEST,*arms[1:]]:
        by_task,distributions,repeats = [],[],[]
        for t in tasks:
            options = [cells[t,a] for a in arms[1:]] if comparison==BEST else [cells[t,comparison]]
            winner = min(options,key=lambda x:(x['mean'],x['arm']))
            a = winner['arm']
            point = winner['ratio']
            sample = (np.maximum.reduce([v['draw'] for v in options])
                      if all(v['draw'] is not None for v in options) else None)
            lo,hi = _limits(sample)
            labels = dict(task=t,primary=arms[0],comparison=comparison,control=a)
            sim = {f'sim_{k}95':_aggregate([v[k] for v in options],max) for k in ('lo','hi')}
            x,y = winner['left_seed'],winner['right_seed']
            row = dict(**labels,objects=winner['objects'],seeds=len(seeds),primary_error=winner['left'],
                       control_error=winner['mean'],ratio=point,
                       gain_pct=None if point is None else 100.*(1.-point),
                       lo95=lo,hi95=hi,**sim,object_wins=winner['object_wins'],
                       object_ties=winner['object_ties'],seed_wins=int((x<y).sum()),
                       seed_ties=int((x==y).sum()))
            comparisons.append(row)
            by_task.append(row)
            distributions.append(sample)
            repeats.append([_ratio(u,v) for u,v in zip(x,y)])
            for i,s in enumerate(seeds):
                left,right = data[t,arms[0],s],data[t,a,s]
                raw.append(dict(**labels,seed=s,primary_error=x[i],control_error=y[i],
                                ratio=repeats[-1][i],outcome='win' if x[i]<y[i] else
                                ('tie' if x[i]==y[i] else 'loss'),budget=left['budget'],
                                **{side+'_'+k:r[k] for side,r in [('primary',left),('control',right)]
                                   for k in ('seconds','inference','steps','params')},
                                primary_overrun=max(0.,left['seconds']-left['budget']),
                                control_overrun=max(0.,right['seconds']-right['budget'])))
        for metric,func in [('geometric',_gmean),('arithmetic',lambda x:np.mean(x,axis=0))]:
            point = _aggregate([r['ratio'] for r in by_task],func)
            lo,hi = _limits(func(np.stack(distributions))
                            if all(x is not None for x in distributions) else None)
            result = dict(primary=arms[0],comparison=comparison,metric=metric,tasks=len(tasks),
                          wins=sum(r['primary_error']<r['control_error'] for r in by_task),
                          ties=sum(r['primary_error']==r['control_error'] for r in by_task),
                          ratio=point,gain_pct=None if point is None else 100.*(1.-point),
                          lo95=lo,hi95=hi,
                          **{k:_aggregate([r[k] for r in by_task],func)
                             for k in ('sim_lo95','sim_hi95')},
                          **{f'ratio_{s}':_aggregate([r[i] for r in repeats],func)
                             for i,s in enumerate(seeds)})
            ratios.append(result)
    return dict(contrasts=comparisons,per_seed=raw,ratios=ratios,costs=costs),critical


def _summary(tables,stamp):
    def fmt(v):
        return 'n/a' if v is None else f'{v:.5g}'
    rows = [r for r in tables['contrasts'] if r['comparison']==BEST]
    lines = [f"# Paired comparison for {stamp['primary']}",'',
             'Lower ratios favor the primary method. Each system uses the lowest evaluated '
             'error among controls, averaged over all objects and seeds. This retrospective '
             'choice gives a conservative comparison for the primary method.','',
             '|Task|Best control|Primary error|Control error|Ratio|Simultaneous 95% interval|'
             'Seed wins|Object wins|','|---|---|---:|---:|---:|---|---:|---:|']
    for r in rows:
        lines.append(f"|{r['task']}|{r['control']}|{fmt(r['primary_error'])}|{fmt(r['control_error'])}|"
                     f"{fmt(r['ratio'])}|{fmt(r['sim_lo95'])} to {fmt(r['sim_hi95'])}|"
                     f"{r['seed_wins']}/{r['seeds']}|{r['object_wins']}/{r['objects']}|")
    lines.extend(['','## Task-balanced means','',
                  '|Comparator|Mean|Ratio|Paired 95% interval|Simultaneous 95% interval|Task wins|',
                  '|---|---|---:|---|---|---:|'])
    for r in tables['ratios']:
        lines.append(f"|{r['comparison']}|{r['metric']}|{fmt(r['ratio'])}|{fmt(r['lo95'])} to "
                     f"{fmt(r['hi95'])}|{fmt(r['sim_lo95'])} to {fmt(r['sim_hi95'])}|"
                     f"{r['wins']}/{r['tasks']}|")
    lines += ['','## Budget and interpretation','',
              f"Training exceeded the stated limit in {stamp['over_budget']} of {stamp['receipts']} "
              f"fits. The maximum overrun was {stamp['max_overrun_seconds']:.6g} seconds. "
              'The comparison retains those fits. Inference time is separate. The audit checks '
              'panel identifiers, ordered groups and reported budgets, without independently '
              'verifying the data supplied to each model or hardware use.','',
              f"{stamp['draws']:,} bootstrap draws resample objects within each system and seeds "
              'jointly across systems, sharing all draws across arms. The test minimum is '
              'reselected in each draw. Seed and object wins compare against the winner fixed '
              'on the full sample. Deterministic repetitions may be identical. Few seeds '
              'provide limited evidence about training variation.','',
              'Simultaneous intervals use the maximum absolute standardized log-ratio departure '
              'over all task and control pairs. Bounds for the test minimum take the largest '
              'lower and upper limits across controls. Aggregate bounds use the same task weights '
              'as their estimates. Missing limits indicate insufficient replication or a zero '
              'error in a denominator or log ratio. No task is silently omitted.']
    return '\n'.join(lines)+'\n'


def report(folder,out,tasks,arms,seeds,primary='Shared',draws=10000):
    """Write CSV tables, a Markdown summary and hashes into a fresh directory."""
    folder,out = Path(folder),Path(out)
    tasks,arms,seeds = list(tasks),list(arms),list(seeds)
    _check(not out.exists(),'fresh output required')
    _check(len(arms)>=2 and primary in arms and BEST not in arms,'invalid primary or controls')
    _check(type(draws) is int and draws>=100,'expected at least 100 bootstrap draws')
    data,pins,panels = _read(folder,tasks,arms,seeds)
    arms = [primary,*[a for a in arms if a!=primary]]
    tables,critical = _tables(data,tasks,arms,seeds,draws)
    excess = [max(0.,r['seconds']-r['budget']) for r in data.values()]
    stamp = dict(tasks=tasks,arms=arms,seeds=seeds,primary=primary,draws=draws,bootstrap_seed=BOOT,
                 panels=panels,receipts=len(data),input_sha256=pins,code_sha256=_digest(Path(__file__).read_bytes()),
                 over_budget=sum(v>0. for v in excess),max_overrun_seconds=max(excess),
                 budget_ok=max(excess)==0.,simultaneous_family=len(tasks)*(len(arms)-1),
                 critical_value=critical,numpy=np.__version__)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'report'
        stage.mkdir()
        for name,rows in tables.items():
            with (stage/(name+'.csv')).open('x',encoding='utf8',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (stage/'summary.md').write_text(_summary(tables,stamp),encoding='utf8')
        _check(pins=={p.name:_digest(p.read_bytes()) for p in folder.glob('*.*.*.json')},
               'receipts changed during review')
        stamp['output_sha256'] = {p.name:_digest(p.read_bytes()) for p in sorted(stage.iterdir())}
        (stage/'audit.json').write_bytes(_encode(stamp))
        stage.rename(out)
    return tables


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--primary',default='Shared')
    p.add_argument('--draws',type=int,default=10000)
    args = p.parse_args()
    report(**vars(args))
    print(args.out/'summary.md')
