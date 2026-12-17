"""Paired audit of Nextop per-object score receipts. No model or data access.

    python -B -m nextop.audit --run out --out review --seeds 13 29 47

For a prespecified comparison supply the entire expected --tasks, --controls
and --seeds lists. Otherwise completeness is conditional on the labels present.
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


COHORTS = dict(public=('AR','CY','LDC','HX','EL','PO'),lake=('Lake',),
               twins=('Darcy','Transport'),synthetic=('Coated','Pulse'))
COHORT = {t:group for group,tasks in COHORTS.items() for t in tasks}
STATIC = ('Base','Kernel','Variational','WeakModes','FlowPotential','FlowRidge',
          'Continuity','ContinuityPRESS','NoFlux')
MATCHED = 200


def require(value,why):
    if not value:
        raise ValueError(why)


def canonical(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj)==len(pairs),'duplicate JSON key')
    return obj


def finite(value):
    return type(value) in (int,float) and math.isfinite(value) and value>=0


def validate(r,path,split):
    task,arm,seed = r['task'],r['arm'],r['seed']
    require(task in COHORT and type(seed) is int and seed>=0 and type(arm) is str
            and arm.replace('_','').replace('-','').isalnum() and
            path.name==f'{task}.{arm}.{seed}.json','invalid identity '+path.name)
    meta = r['meta']
    require(isinstance(meta,dict) and meta.get('task',task)==task,'bad metadata '+path.name)
    require(all(type(r[k]) is int and r[k]>=0 for k in ('params','steps')) and
            finite(r['seconds']),'invalid counters '+path.name)
    for k in ('matched_seconds','setup','inference','cap'):
        if r.get(k) is not None:
            require(finite(r[k]),'invalid '+k+' '+path.name)
    errors = r['errors']
    require(type(errors) is list and errors and all(map(finite,errors)),
            'invalid object errors '+path.name)
    count = meta.get(split+'_count')
    require(count is None or count==len(errors),'object count '+path.name)
    if 'val_count' in meta or 'test_count' in meta:
        require(count is not None,'wrong evaluation split '+path.name)
    if split+'_groups_sha256' in meta:
        token = meta[split+'_groups_sha256']
        require(isinstance(token,str) and len(token)==64 and
                all(c in '0123456789abcdef' for c in token),'invalid group digest '+path.name)
    match = r.get('matched_errors')
    if match is not None:
        require(arm not in STATIC and r['steps']>=MATCHED and r.get('matched_steps')==MATCHED and
                type(match) is list and len(match)==len(errors) and all(map(finite,match)),
                'invalid matched prefix '+path.name)
    return task,arm,seed


def read_panel(folder,primary='Response',controls=None,seeds=None,tasks=None,split='val'):
    """Check each selected task in full, even when reporting an arm subset."""
    require(split in ('val','test'),'unknown split')
    records,meta,sizes,pins = {},{},{},{}
    for p in sorted(Path(folder).glob('*.*.*.json')):
        require(p.is_file() and not p.is_symlink(),'invalid receipt path '+str(p))
        if tasks is not None and p.name.split('.')[0] not in tasks:
            continue
        raw = p.read_bytes()
        r = json.loads(raw,object_pairs_hook=unique)
        key = validate(r,p,split)
        t = key[0]
        require(key not in records,'duplicate receipt '+p.name)
        require(canonical(meta.setdefault(t,r['meta']))==canonical(r['meta']),
                'different object metadata '+p.name)
        require(sizes.setdefault(t,len(r['errors']))==len(r['errors']),
                'unpaired objects '+p.name)
        records[key] = r
        pins[p.name] = sha(raw)
    require(records,'empty panel')
    inferred = dict(tasks=tasks is None,controls=controls is None,seeds=seeds is None)
    tasks = list(tasks) if tasks is not None else [t for t in COHORT if t in meta]
    seeds = list(seeds) if seeds is not None else sorted({k[2] for k in records})
    controls = list(controls) if controls is not None else sorted({k[1] for k in records}-{primary})
    for labels in (tasks,controls,seeds):
        require(labels and len(set(labels))==len(labels),'empty or duplicate panel labels')
    require(primary not in controls,'primary included as control')
    missing = [f'{t}.{a}.{s}' for t in tasks for a in [primary,*controls] for s in seeds
               if (t,a,s) not in records]
    require(not missing,f'incomplete panel ({len(missing)}) '+', '.join(missing[:10]))
    stamp = dict(split=split,tasks=tasks,primary=primary,controls=controls,seeds=seeds,
                 inferred=inferred,metadata=meta,input_sha256=pins,
                 selected_fits=len(tasks)*(1+len(controls))*len(seeds),
                 group_order_verified_by_metadata={t:split+'_groups_sha256' in meta[t] for t in tasks})
    return records,stamp


def _weights(rng,n,count):
    return rng.multinomial(n,np.full(n,1./n),size=count)/n


def bootstrap(values,seed_weights,draws,rng):
    """Methods × seeds × objects. Objects are shared across all seeds.

    Within this task all arms use exactly the same resampled objects. The same
    seed multiplicities are also reused across tasks for the geometric mean.
    """
    m,s,n = values.shape
    require(seed_weights.shape==(draws,s),'wrong seed panel')
    boot = np.empty((draws,m))
    for i in range(0,draws,128):
        count = min(draws-i,128)
        multiplicity = seed_weights[i:i+count,:,None]*_weights(rng,n,count)[:,None,:]
        boot[i:i+count] = np.einsum('bsn,msn->bm',multiplicity,values,optimize=False)
    return boot


def holm(rows):
    """Step-down familywise adjustment across all eligible tasks and arms."""
    tests = sorted((r for r in rows if r['p'] is not None),key=lambda r:r['p'])
    maximum = 0.
    for i,r in enumerate(tests):
        maximum = max(maximum,min(1.,(len(tests)-i)*r['p']))
        r['holm_p'] = maximum
    return len(tests)


def interval(samples):
    return tuple(float(x) for x in np.quantile(samples,[.025,.975]))


def ratio(a,b):
    return float(a/b) if b>0 else None


def paired(values,boot,names,tag):
    means = values.mean((1,2))
    _,s,n = values.shape
    for j,arm in enumerate(names[1:],1):
        d = values[j]-values[0]
        estimate = float(d.mean())
        r = ratio(means[0],means[j])
        row = dict(**tag,control=arm,objects=n,seeds=s,primary_error=float(means[0]),
                   control_error=float(means[j]),ratio=r,gain_pct=None if r is None else 100*(1-r),
                   difference=estimate,seed_wins=int((d.mean(1)>0).sum()),
                   object_wins=int((d.mean(0)>0).sum()),ratio_lo95=None,ratio_hi95=None,
                   diff_lo95=None,diff_hi95=None,p=None,holm_p=None)
        if min(s,n)>1:
            sampled = boot[:,j]-boot[:,0]
            row['diff_lo95'],row['diff_hi95'] = interval(sampled)
            # Two-sided, centered empirical null for the paired mean difference.
            count = np.count_nonzero(np.abs(sampled-estimate)>=abs(estimate))
            row['p'] = (1+int(count))/(1+len(sampled))
            if np.all(boot[:,j]>0):
                row['ratio_lo95'],row['ratio_hi95'] = interval(boot[:,0]/boot[:,j])
        yield row


def _arm_summary(task,arm,rows):
    neural = arm not in STATIC and any(r['params'] for r in rows)
    matched = [r for r in rows if r.get('matched_errors') is not None]
    complete = neural and len(matched)==len(rows)
    def average(key):
        if any(r.get(key) is None for r in rows):
            return None
        return float(np.mean([r[key] for r in rows],dtype=float))
    return dict(task=task,cohort=COHORT[task],arm=arm,seeds=len(rows),
                objects=len(rows[0]['errors']),error=average('errors'),
                params=average('params'),seconds=average('seconds'),steps=average('steps'),
                setup=average('setup'),inference=average('inference'),
                matched='complete' if complete else ('incomplete' if neural else 'not_applicable'),
                matched_seeds=len(matched),matched_steps=MATCHED if neural else None,
                matched_error=average('matched_errors') if complete else None,
                matched_seconds=average('matched_seconds') if complete else None)


def _strongest(tag,values,boot,names):
    means = values.mean((1,2))
    best = min(range(1,len(names)),key=lambda j:(means[j],names[j]))
    point = ratio(means[0],means[best])
    sampled = None
    if min(values.shape[1:])>1 and np.all(boot[:,1:]>0):
        sampled = boot[:,0]/boot[:,1:].min(1)
    row = dict(**tag,control=names[best],controls='|'.join(names[1:]),
               primary_error=float(means[0]),control_error=float(means[best]),ratio=point,
               ratio_lo95=None,ratio_hi95=None)
    if sampled is not None:
        row['ratio_lo95'],row['ratio_hi95'] = interval(sampled)
    return row,sampled


def aggregates(best,tasks,mode,primary):
    """Fixed task set. Do not pool objects from systems with different units."""
    for group,universe in [*COHORTS.items(),('all',tasks)]:
        wanted = [t for t in tasks if t in universe]
        if not wanted:
            continue
        usable = [t for t in wanted if t in best and best[t][0]['ratio'] is not None]
        result = dict(cohort=group,mode=mode,primary=primary,tasks='|'.join(usable),
                      task_count=len(usable),expected=len(wanted),
                      unavailable='|'.join(t for t in wanted if t not in usable),
                      geometric_ratio=None,ratio_lo95=None,ratio_hi95=None,wins=None)
        if usable:
            ratios = [best[t][0]['ratio'] for t in usable]
            result['geometric_ratio'] = (float(np.exp(np.log(ratios).mean()))
                                         if min(ratios)>0 else 0.)
            result['wins'] = sum(r<1. for r in ratios)
            sampled = [best[t][1] for t in usable]
            if all(v is not None for v in sampled):
                with np.errstate(divide='ignore'):
                    dist = np.exp(np.log(np.stack(sampled)).mean(0))
                result['ratio_lo95'],result['ratio_hi95'] = interval(dist)
        yield result


def analyze(records,stamp,draws=10000,seed=607):
    require(type(draws) is int and draws>=100,'at least 100 bootstrap draws required')
    tasks,seeds,primary = stamp['tasks'],stamp['seeds'],stamp['primary']
    arms = [primary,*stamp['controls']]
    summaries,contrasts,bests,ratios,seed_table = [],[],[],[],[]
    tags = dict(final={},matched={})
    seed_weights = _weights(np.random.default_rng(seed),len(seeds),draws)
    for task in tasks:
        group = {arm:[records[task,arm,s] for s in seeds] for arm in arms}
        complete = []
        for arm,rows in group.items():
            summary = _arm_summary(task,arm,rows)
            summaries.append(summary)
            if summary['matched']=='complete':
                complete.append(arm)
            for r in rows:
                match = r.get('matched_errors')
                seed_table.append(dict(task=task,cohort=COHORT[task],arm=arm,seed=r['seed'],
                                       error=float(np.mean(r['errors'])),steps=r['steps'],
                                       seconds=r['seconds'],params=r['params'],
                                       matched_error=None if match is None else float(np.mean(match))))
        for mode,names,key in [('final',arms,'errors'),('matched',complete,'matched_errors')]:
            if len(names)<2 or primary not in names:
                continue
            values = np.asarray([[r[key] for r in group[arm]] for arm in names],dtype=float)
            rng = np.random.default_rng([seed,1,list(COHORT).index(task)])
            boot = bootstrap(values,seed_weights,draws,rng)
            tag = dict(task=task,cohort=COHORT[task],mode=mode,primary=primary)
            contrasts.extend(paired(values,boot,names,tag))
            tags[mode][task] = _strongest(tag,values,boot,names)
            bests.append(tags[mode][task][0])
    families = {}
    for mode,best in tags.items():
        families[mode] = holm([r for r in contrasts if r['mode']==mode])
        ratios.extend(aggregates(best,tasks,mode,primary))
    tables = dict(summary=summaries,per_seed=seed_table,contrasts=contrasts,
                  strongest=bests,ratios=ratios)
    return tables,dict(draws=draws,bootstrap_seed=seed,matched_steps=MATCHED,
                       holm_family_sizes=families,
                       sampling='paired crossed seed and object bootstrap within each task',
                       interval='percentile 95%, unadjusted',
                       testing='two-sided centered paired bootstrap, Holm across tasks and controls per mode',
                       ratio='mean primary / mean control, lower is better',
                       difference='mean control minus mean primary',
                       strongest='minimum mean control error, reselected in each draw, descriptive',
                       aggregation='equal weight per available task, fixed task population')


def report(tables,stamp):
    def fmt(value):
        return 'n/a' if value is None else format(value,'.5g')
    label = 'Development' if stamp['split']=='val' else 'Holdout'
    lines = [f"# {label} comparison for {stamp['primary']}",'',
             'Ratios below one favor the primary method. The lowest mean error among the '
             'selected controls defines a descriptive comparator on each task. Each bootstrap '
             'draw repeats that selection. The task set stays fixed.','',
             '|Budget|Task|Best control|Primary error|Control error|Ratio|95% interval|',
             '|---|---|---|---:|---:|---:|---|']
    for r in tables['strongest']:
        lines.append(f"|{r['mode']}|{r['task']}|{r['control']}|{fmt(r['primary_error'])}|"
                     f"{fmt(r['control_error'])}|{fmt(r['ratio'])}|"
                     f"{fmt(r['ratio_lo95'])} to {fmt(r['ratio_hi95'])}|")
    lines.extend(['','|Budget|Cohort|Tasks available|Wins|Geometric mean ratio|95% interval|',
                  '|---|---|---:|---:|---:|---|'])
    for r in tables['ratios']:
        lines.append(f"|{r['mode']}|{r['cohort']}|{r['task_count']}/{r['expected']}|"
                     f"{fmt(r['wins'])}|{fmt(r['geometric_ratio'])}|"
                     f"{fmt(r['ratio_lo95'])} to {fmt(r['ratio_hi95'])}|")
    lines.extend(['','The 200-update comparison requires a snapshot for every selected seed. '
                  'Analytic methods have no update count. See summary.csv for missing prefixes '
                  'and strongest.csv for the eligible controls in each task.','',
                  'The percentile intervals are unadjusted. contrasts.csv reports two-sided '
                  'paired differences and Holm-adjusted p values across all task and control '
                  'pairs within each budget. With few independent seeds these estimates are exploratory.'])
    if any(stamp['inferred'].values()):
        lines.extend(['','Some panel labels were inferred from available files. '
                      'An entirely absent label cannot be detected on an inferred axis.'])
    if not all(stamp['group_order_verified_by_metadata'].values()):
        lines.extend(['','At least one task lacks an ordered group digest. Its pairing assumes '
                      'that object order agrees across receipts.'])
    return '\n'.join(lines)+'\n'


def generate(run,out,*,primary='Response',controls=None,seeds=None,tasks=None,
             split='val',draws=10000,seed=607):
    run,out = Path(run),Path(out)
    require(not out.exists(),'choose a new report directory')
    records,stamp = read_panel(run,primary,controls,seeds,tasks,split)
    tables,policy = analyze(records,stamp,draws,seed)
    out.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'report'
        stage.mkdir()
        for name,rows in tables.items():
            with (stage/(name+'.csv')).open('x',encoding='utf8',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (stage/'report.md').write_text(report(tables,stamp),encoding='utf8')
        stamp.update(policy=policy,code_sha256=sha(Path(__file__).read_bytes()),
                     output_sha256={p.name:sha(p.read_bytes()) for p in sorted(stage.iterdir())})
        require(stamp['input_sha256']==read_panel(run,primary,controls,seeds,tasks,split)[1]['input_sha256'],
                'receipts changed while reporting')
        (stage/'audit.json').write_text(json.dumps(stamp,sort_keys=True,indent=2,allow_nan=False)+'\n',
                                        encoding='utf8')
        stage.rename(out)
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--primary',default='Response')
    p.add_argument('--controls',nargs='+')
    p.add_argument('--seeds',nargs='+',type=int)
    p.add_argument('--tasks',nargs='+',choices=list(COHORT))
    p.add_argument('--split',choices=('val','test'),default='val')
    p.add_argument('--draws',default=10000,type=int)
    p.add_argument('--seed',default=607,type=int)
    args = p.parse_args()
    generate(**vars(args))
    print(args.out/'report.md')


if __name__=='__main__':
    main()
