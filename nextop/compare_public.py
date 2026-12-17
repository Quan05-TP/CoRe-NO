"""Audit and compare public_replay receipts without opening checkpoints or samples.

    python -B -m nextop.compare_public --public D/public --out D/review \
        --runs D/run1 D/run2 D/run3 D/run4 D/extension

Keep this offline program out of an already sealed scoring source tree.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from . import audit
from .audit import require,sha


# Explicit comparison plan. Check every name against the supplied seal.
TASKS = ('HX','LDC','EL','PO','CY','AR')
SEEDS = (13,29,47)
COUNTS = dict(HX=310,LDC=988,EL=256,PO=256,CY=100,AR=496)
POINTS = dict(HX=627,LDC=841,EL=256,PO=256,AR=256)
ROUTE = dict(HX='Continuity',LDC='Continuity',EL='WeakModes',PO='WeakModes',CY='Flow',AR='Flow')
COMMON = ('Kernel','DeepONet','FNO','CNO','GINO','MIMONet','TNP','Transolver',
          'LearnedCondensation','GlobalGaussian')
PREVIOUS = ('QPE','NoCompression')
CORE = ('Propagate',*COMMON,'Base','Response','Direct','InSample','Free',*PREVIOUS)
EXPERTS = dict(HX=['ReflectionDirect','IDWRidge'],LDC=['RotationDirect'],EL=['XGAOT'],
               PO=['XRIGNO'],CY=['MGN_history'],AR=['PanelDirect','PressureGF'])
EXTRA = {**{t:['MeshDual','MeshLinear','NoMesh','Continuity','ContinuityPRESS'] for t in ('HX','LDC')},
         **{t:['ModeOnly','NoTrend','JointModes','Conditional','Variational','WeakModes'] for t in ('EL','PO')},
         **{t:['Flow','FlowRidge','FlowStraight','FlowPotential'] for t in ('CY','AR')}}
EXTRA['HX'].append('NoFlux')
SAMPLING = 'one per group, full HX/LDC/CY, 256 area draws for EL/PO/AR'
TRAIN_FIELDS = ('params','steps','seconds','setup','cap','batch','state_elements','peak_bytes')
SPLIT_FIELDS = ('count','groups_sha256','inputs_sha256','x_range','q_range')


def encoded(obj):
    # Identical to holdout._write, including the trailing newline.
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def read(path,expected=None):
    require(path.is_file() and not path.is_symlink(),'missing or linked '+str(path))
    raw = path.read_bytes()
    h = sha(raw)
    require(expected is None or h==expected,'digest mismatch '+str(path))
    obj = json.loads(raw,object_pairs_hook=audit.unique)
    audit.canonical(obj)
    return obj,h


def arms(task):
    return (*CORE,*EXTRA[task],*EXPERTS[task])


def pools(task,primary):
    return dict(common10=COMMON,legacy12=(*COMMON,*PREVIOUS),
                standard=(*COMMON,*PREVIOUS,*EXPERTS[task]),
                extended=tuple(a for a in arms(task) if a!=primary))


def checksum(h):
    return type(h) is str and len(h)==64 and all(c in '0123456789abcdef' for c in h)


def _panel(meta,split):
    keys = [meta[split+'_'+k+'_sha256'] for k in ('groups','inputs','labels')]
    require(all(map(checksum,keys)) and sha(''.join(keys).encode())==meta[split+'_sha256'],
            'inconsistent panel digest '+split)
    for arm in ('x','q'):
        lo,hi = meta[split+'_'+arm+'_range']
        require(0<lo<=hi,'bad panel range')


def _run_folders(paths):
    for path in map(Path,paths):
        if (path/'policy.json').is_file():
            yield path
        else:
            # extension is physically one queue per public system.
            for t in TASKS:
                yield path/t


def validation(paths,lock):
    """Match downloaded paths to the original remote queues by receipt hashes."""
    policies = lock['policies']
    sources = {info['complete']:src for src,info in policies.items()}
    require(len(sources)==len(policies),'repeated queue digest')
    seen,values = set(),{}
    for root in _run_folders(paths):
        done,pin = read(root/'complete.json')
        require(pin in sources and pin not in seen,'unexpected or duplicate run '+str(root))
        seen.add(pin)
        origin = sources[pin]
        policy,policy_sha = read(root/'policy.json',policies[origin]['policy'])
        require(policy_sha==done['policy'] and policy['data_seed']==20261218 and
                policy['split']=='val' and policy['seeds']==list(SEEDS) and policy['save_weights']
                and all(policy[k]==v for k,v in lock['budget'].items()),'validation queue changed')
        keys = {f'{t}.{a}.{s}' for t in policy['tasks'] for a in policy['arms'] for s in SEEDS}
        require(keys==set(done['receipts']),'incomplete validation queue')
        for t in TASKS:
            if t not in policy['tasks']:
                continue
            panel = lock['panels'][t]
            require(panel['task']==t and panel['sensors']==panel['target_observations']==0
                    and panel['group_overlap']==0 and panel['data_seed']==20261218 and
                    panel['validation']==('center' if t in ('HX','LDC') else 'atlas'),
                    'unexpected development split '+t)
            for split in ('train','val'):
                _panel(panel,split)
            local = root/'panel'/(t+'.json')
            if local.exists():
                require(read(local)[0]==panel,'different panel '+t)
            for arm in policy['arms']:
                for s in SEEDS:
                    key = f'{t}.{arm}.{s}'
                    require(key in lock['jobs'] and key not in values,'unexpected development fit '+key)
                    job = lock['jobs'][key]
                    path = root/(key+'.json')
                    r,rh = read(path,done['receipts'][key])
                    require(audit.validate(r,path,'val')==(t,arm,s) and
                            (job['task'],job['arm'],job['seed'])==(t,arm,s) and
                            job['run']==origin and job['receipt_sha256']==rh and r['meta']==panel and
                            checksum(r['sha256']) and r['sha256']==job['sha256'] and
                            job['training']=={k:r[k] for k in TRAIN_FIELDS} and
                            r['matched_steps']==policy['matched'] and r['cap']==policy['seconds']
                            and r['batch']==policy['batch'],'training bind '+key)
                    values[key] = float(np.mean(r['errors']))
    require(seen==set(sources) and set(values)==set(lock['jobs']),'missing validation queue')
    return {t:{a:float(np.mean([values[f'{t}.{a}.{s}'] for s in SEEDS])) for a in arms(t)}
            for t in TASKS}


def choose(values):
    """Selection uses only the development errors, averaged over the three seeds."""
    return {(t,method,pool):min(candidates,key=lambda a:(values[t][a],a))
            for t in TASKS for method in ('Propagate',ROUTE[t])
            for pool,candidates in pools(t,method).items()}


def _scores(public,lock,pin,done,manifest):
    records,panels = {},{}
    for t in TASKS:
        committed = {}
        for arm in arms(t):
            for s in SEEDS:
                key = f'{t}.{arm}.{s}'
                job = lock['jobs'][key]
                p = public/(key+'.json')
                r,_ = read(p,done['receipts'][key])
                require(audit.validate(r,p,'test')==(t,arm,s) and r['matched_errors'] is None and
                        r['sha256']==job['sha256'] and checksum(r['prediction_sha256']) and
                        {k:r[k] for k in TRAIN_FIELDS}==job['training'] and audit.finite(r['inference']),
                        'test identity or training mismatch '+key)
                meta = r['meta']
                require(panels.setdefault(t,meta)==meta and meta['task']==t and
                        meta['seal_sha256']==pin and meta['train_sha256']==lock['panels'][t]['train_sha256']
                        and meta['test_count']==COUNTS[t] and meta['sampling']==SAMPLING,
                        'unpaired test panel '+key)
                committed[key] = {k:r[k] for k in ('prediction_sha256','inference')}
                records[t,arm,s] = r
        _panel(meta,'test')
        if t in POINTS:
            require(meta['test_q_range']==[POINTS[t]]*2,'wrong target quadrature '+t)
        # public_replay.commit pins the complete predictions.json for each
        # task. Recreate those exact bytes from the scored compact receipts.
        inputs = {'test_'+name:meta['test_'+name] for name in SPLIT_FIELDS}
        obj = dict(task=t,seal_sha256=pin,inputs=inputs,records=committed)
        require(sha(encoded(obj))==manifest['tasks'][t],'forecast commitment mismatch '+t)
    return records,panels


def load(public,runs,seal=None,manifest=None):
    public = Path(public)
    seal = Path(seal) if seal else public.parent/'publicseal.json'
    manifest = Path(manifest) if manifest else public.parent/'manifest.json'
    done,cd = read(public/'complete.json')
    lock,pin = read(seal,done['seal_sha256'])
    index,md = read(manifest,done['manifest_sha256'])
    require(index['seal_sha256']==pin and set(index['tasks'])==set(TASKS),'incomplete forecast set')
    spec = dict(tasks=list(TASKS),seeds=list(SEEDS),arms=list(CORE),experts=EXPERTS,extra=EXTRA)
    require(lock['version']==1 and all(done[k]==lock[k]==v for k,v in spec.items()),
            'unexpected replay design')
    keys = {f'{t}.{a}.{s}' for t in TASKS for a in arms(t) for s in SEEDS}
    require(keys==set(done['receipts'])==set(lock['jobs'])==
            {p.stem for p in public.glob('*.*.*.json')},'incomplete or foreign scores')
    val = validation(runs,lock)
    selected = choose(val)
    records,panels = _scores(public,lock,pin,done,index)
    return val,selected,records,dict(complete_sha256=cd,seal_sha256=pin,manifest_sha256=md,
                                     fits=len(keys),panels=panels,budget=lock['budget'],
                                     policies=lock['policies'],validation_panels=lock['panels'])


def _draws(values,draws,seed,task_index,seed_weights):
    """Keep each object paired across methods and all three observed fits."""
    m,s,n = values.shape
    rng = np.random.default_rng([seed,task_index,20261218])
    obj = np.empty((draws,m))
    crossed = np.empty_like(obj)
    for i in range(0,draws,128):
        block = slice(i,min(i+128,draws))
        count = block.stop-block.start
        # Reuse object indices across all arms and seeds within each system.
        idx = rng.integers(n,size=(count,n))+n*np.arange(count)[:,None]
        w = np.bincount(idx.ravel(),minlength=n*count).reshape(count,n)/n
        tmp = np.einsum('bn,msn->bms',w,values,optimize=False)
        obj[block] = tmp.mean(2)
        crossed[block] = np.einsum('bms,bs->bm',tmp,seed_weights[block])
    require(np.all(obj>0) and np.all(crossed>0),'zero mean error has no log ratio')
    return obj,crossed


def _ci(values):
    return [float(v) for v in np.quantile(values,[.025,.975])]


def _gmean(v,axis=0):
    return np.exp(np.log(v).mean(axis))


def _prepare(val,records,draws,seed):
    sw = np.random.default_rng(seed).multinomial(len(SEEDS),[1/len(SEEDS)]*len(SEEDS),
                                                size=draws)/len(SEEDS)
    maximum = np.zeros(draws)
    stats,raw,single = {},[],[]
    for i,t in enumerate(TASKS):
        names = arms(t)
        rows = [[records[t,a,s] for s in SEEDS] for a in names]
        values = np.array([[r['errors'] for r in jobs] for jobs in rows],dtype=float)
        obs,cross = _draws(values,draws,seed,i,sw)
        per = values.mean(2)
        mean = per.mean(1)
        require(np.all(mean>0),'undefined score ratio '+t)
        for j,a in enumerate(names):
            runs = rows[j]
            raw.append(dict(task=t,arm=a,objects=values.shape[-1],validation=val[t][a],test=mean[j],
                            identical_errors=bool((values[j]==values[j,:1]).all()),
                            distinct_predictions=len({r['prediction_sha256'] for r in runs}),
                            **{f'test_{s}':per[j,b] for b,s in enumerate(SEEDS)},
                            **{k:np.mean([r[k] for r in runs]) for k in
                               ('seconds','steps','params','setup','inference')}))
        for method in ('Propagate',ROUTE[t]):
            j = names.index(method)
            for k,a in enumerate(names):
                if j==k:
                    continue
                ratio = float(mean[j]/mean[k])
                sample = obs[:,j]/obs[:,k]
                log = np.log(sample)
                scale = float(log.std(ddof=1))
                if scale>1.e-12:
                    maximum = np.maximum(maximum,np.abs(log-np.log(ratio))/scale)
                else:
                    scale = 0.
                lo,hi = _ci(sample)
                key = t,method,a
                row = dict(task=t,primary=method,control=a,objects=values.shape[-1],
                           primary_error=mean[j],control_error=mean[k],ratio=ratio,
                           lo95=lo,hi95=hi,log_se=scale,
                           object_wins=int((values[j].mean(0)<values[k].mean(0)).sum()),
                           seed_wins=int((per[j]<per[k]).sum()))
                single.append(row)
                stats[key] = dict(row=row,boot=sample,cross=cross[:,j]/cross[:,k],
                                  per=per[j]/per[k],left=per[j],right=per[k])
    critical = float(np.quantile(maximum,.95))
    for row in single:
        radius = critical*row['log_se']
        row.update(sim_lo95=row['ratio']*np.exp(-radius),sim_hi95=row['ratio']*np.exp(radius))
    return stats,raw,single,critical


def analyze(val,selected,records,draws=10000,seed=607):
    require(type(draws) is int and draws>=100,'at least 100 draws required')
    stats,raw,pairs,critical = _prepare(val,records,draws,seed)
    comparisons,per_seed,aggregates = [],[],[]
    collected = {}
    for t in TASKS:
        for strategy,method in [('general','Propagate'),('routed',ROUTE[t])]:
            for pool,controls in pools(t,method).items():
                panel = {a:stats[t,method,a] for a in controls}
                valbest = selected[t,method,pool]
                best = min(panel,key=lambda a:(panel[a]['row']['control_error'],a))
                for selection,winner in [('validation',valbest),('test_minimum',best)]:
                    v = panel[winner]
                    # An upper envelope of simultaneous bounds protects the
                    # data-dependent choice of the smallest denominator.
                    candidates = list(panel.values()) if selection=='test_minimum' else [v]
                    boot,cross = [np.maximum.reduce([x[k] for x in candidates]) for k in ('boot','cross')]
                    lo,hi = _ci(boot)
                    clo,chi = _ci(cross)
                    labels = dict(task=t,strategy=strategy,primary=method,pool=pool,
                                  selection=selection,control=winner)
                    row = dict(**labels,control_count=len(panel),validation_error=val[t][winner],
                               primary_validation=val[t][method],test_best=best,validation_best=valbest,
                               primary_error=v['row']['primary_error'],control_error=v['row']['control_error'],
                               ratio=v['row']['ratio'],gain_pct=100*(1-v['row']['ratio']),
                               lo95=lo,hi95=hi,crossed_lo95=clo,crossed_hi95=chi,
                               sim_lo95=max(x['row']['sim_lo95'] for x in candidates),
                               sim_hi95=max(x['row']['sim_hi95'] for x in candidates),
                               object_wins=v['row']['object_wins'],objects=v['row']['objects'],
                               seed_wins=v['row']['seed_wins'])
                    comparisons.append(row)
                    collected.setdefault((strategy,pool,selection),[]).append((row,boot,cross,v['per']))
                    for j,s in enumerate(SEEDS):
                        per_seed.append(dict(**labels,seed=s,primary_error=v['left'][j],
                                             control_error=v['right'][j],ratio=v['per'][j],
                                             outcome='win' if v['per'][j]<1. else
                                             ('loss' if v['per'][j]>1. else 'tie')))
    for (strategy,pool,selection),items in collected.items():
        require([r['task'] for r,*_ in items]==list(TASKS),'incomplete equal-task aggregate')
        rows,boot,cross,per = zip(*items)
        ratios = np.array([r['ratio'] for r in rows])
        for metric,func in [('geometric',_gmean),('arithmetic',np.mean)]:
            point = float(func(ratios))
            lo,hi = _ci(func(np.stack(boot),0))
            clo,chi = _ci(func(np.stack(cross),0))
            aggregates.append(dict(strategy=strategy,pool=pool,selection=selection,metric=metric,
                                   tasks=len(rows),task_wins=int((ratios<1.).sum()),ratio=point,
                                   gain_pct=100*(1-point),lo95=lo,hi95=hi,crossed_lo95=clo,
                                   crossed_hi95=chi,sim_lo95=func([r['sim_lo95'] for r in rows]),
                                   sim_hi95=func([r['sim_hi95'] for r in rows]),
                                   **{f'ratio_{s}':x for s,x in zip(SEEDS,func(np.stack(per),0))}))
    return dict(raw=raw,pairs=pairs,comparisons=comparisons,per_seed=per_seed,
                aggregates=aggregates),critical


def summary(tables,stamp):
    lines = ['# Public replay of external-only field reconstruction','',
             'Each ratio divides the primary error by the comparator error. Values below '
             'one favor the primary method. The comparison averages normalized RMSE over '
             'objects and the three trained repeats, then weights each of six tasks equally.','',
             '## Standard controls chosen on validation','',
             '|Task|Primary|Control|Primary RMSE|Control RMSE|Ratio|Simultaneous 95% interval|'
             'Seed wins|Object wins|',
             '|---|---|---|---:|---:|---:|---|---:|---:|']
    for row in tables['comparisons']:
        if row['pool']=='standard' and row['selection']=='validation':
            lines.append('|{task}|{primary}|{control}|{primary_error:.5g}|{control_error:.5g}|'
                         '{ratio:.4f}|{sim_lo95:.4f} to {sim_hi95:.4f}|{seed_wins}/3|'
                         '{object_wins}/{objects}|'.format(**row))
    lines += ['','## Task-balanced ratios','',
              '|Strategy|Controls|Selection|Wins|Geometric mean|Paired 95% interval|'
              'Simultaneous 95% interval|Arithmetic mean|',
              '|---|---|---|---:|---:|---|---|---:|']
    means = {(r['strategy'],r['pool'],r['selection']):r['ratio'] for r in tables['aggregates']
             if r['metric']=='arithmetic'}
    for r in tables['aggregates']:
        if r['metric']=='geometric':
            other = means[r['strategy'],r['pool'],r['selection']]
            lines.append('|{strategy}|{pool}|{selection}|{task_wins}/6|{ratio:.4f}|'
                         '{lo95:.4f} to {hi95:.4f}|{sim_lo95:.4f} to {sim_hi95:.4f}|'
                         '{arith:.4f}|'.format(**r,arith=other))
    lines += ['','## Comparison design','',
              '- General uses Propagate throughout. Its implementation switches to a geometry '
              'solver when the training mesh and external trace qualify.',
              '- Routed uses Continuity for HX and LDC, WeakModes for PO and EL, and Flow '
              'for CY and AR. Routing is fixed by system class in this analysis.',
              '- Common10 includes Kernel and nine neural operators. Legacy12 adds QPE and '
              'NoCompression refitted under the same external-only protocol. Standard '
              'adds the task experts. Extended includes every other replayed arm, including '
              'the alternative primary method and available ablations.',
              '- Validation selection minimizes the mean validation error across all objects '
              'and seeds. Ties use alphabetical arm order. Test minimum picks the lowest '
              'mean test error and is descriptive. Both choices remain fixed across the '
              'three rows per task in per_seed.csv.',
              '- Each object has equal weight. CY uses one hashed window per trajectory. '
              'HX and LDC use the entire center cloud. EL, PO and AR use 256 deterministic '
              'area-proportional draws, allowing repeated nodes. The original atlas reports '
              'used different sampling and observation protocols.','',
              '## Uncertainty and limitations','',
              f"The analysis uses {stamp['draws']:,} paired object bootstrap draws within each task. "
              'Each draw shares object indices across methods and all three fitted repeats. '
              'The ordinary intervals condition on those fits. Crossed intervals in the CSVs '
              'also resample seeds jointly across tasks. Repeated deterministic fits can be '
              'identical, and three seeds provide limited evidence about training variation.','',
              f"The simultaneous limits use the 95th percentile of the maximum absolute "
              f"standardized log-ratio departure across {len(tables['pairs'])} arm contrasts "
              f"(critical value {stamp['critical_value']:.4f}). Bounds for the test minimum "
              'take the largest lower and upper limits across eligible controls. Task means '
              'combine the respective limits monotonically. Ordinary bootstrap intervals '
              'reselect the test minimum in each draw. Validation selection stays fixed.','',
              'This is a secondary replay of previously used public splits. The seal records '
              'the fitted arms and development panels. It does not establish the date of '
              'primary-method designation. The review verifies the scored JSON receipts '
              'against the supplied seal and forecast commitments. It does not re-read '
              'checkpoints, predictions or field data. A common training cap allows '
              'different numbers of updates and different costs for analytic methods. '
              'Only final checkpoints are available.']
    return '\n'.join(lines)+'\n'


def generate(public,runs,out,*,seal=None,manifest=None,draws=10000,seed=607):
    out = Path(out)
    require(not out.exists(),'fresh output directory required')
    val,selected,records,stamp = load(public,runs,seal,manifest)
    tables,critical = analyze(val,selected,records,draws,seed)
    stamp.update(code_sha256={p.name:sha(p.read_bytes()) for p in
                             (Path(__file__),Path(audit.__file__))},
                 tasks=list(TASKS),seeds=list(SEEDS),primary='Propagate',routes=ROUTE,
                 controls={t:{m:pools(t,m) for m in ('Propagate',ROUTE[t])} for t in TASKS},
                 draws=draws,bootstrap_seed=seed,critical_value=critical,numpy=np.__version__,
                 intervals='paired object percentiles, crossed seed sensitivity, simultaneous log ratios',
                 verified_forecast_commitments=True,weight_bytes_checked=False,
                 selected_by_validation={'.'.join(k):v for k,v in selected.items()})
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'review'
        stage.mkdir()
        for name,rows in tables.items():
            with (stage/(name+'.csv')).open('x',encoding='utf8',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (stage/'summary.md').write_text(summary(tables,stamp),encoding='utf8')
        stamp['output_sha256'] = {p.name:sha(p.read_bytes()) for p in sorted(stage.iterdir())}
        (stage/'audit.json').write_bytes(encoded(stamp))
        stage.rename(out)
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--public',type=Path,required=True)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seal',type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--draws',type=int,default=10000)
    p.add_argument('--seed',type=int,default=607)
    a = p.parse_args()
    generate(**vars(a))
    print(a.out/'summary.md')


if __name__=='__main__':
    main()
