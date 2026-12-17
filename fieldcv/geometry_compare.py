"""Pair the locked geometry study with the five center ledgers and GPU scores.

Only completed score exports are read. No refitting, label files or model
selection are needed. The gain columns use the fractions in center_compare.
"""
import argparse
import csv
from pathlib import Path

from . import center_compare as base, center_control, center_geometry, center_dual
from .center_compare import cc, ex, np, require, run, SEEDS


GEOMETRY = '6e7372ab1b559994d31cb64bfab42738367c2bf4391e167bb3ede152f6136a74'
DUAL = '12a65fea6f349203824864acc9ec7182ac64d1fa36b645d0747b8fb268da1b36'
PRIMARY = 'geometry'
ATOL = RTOL = 1.e-6


def inputs(gpu):
    """Pin receipts and their files before and after computing the report."""
    files = {}
    for mod in (cc, ex, center_control, center_geometry, center_dual):
        folder = mod.OUT
        name = mod.__name__.split('.')[-1]
        receipt = folder/'complete.json'
        files[name+'/complete.json'] = run.digest(receipt)
        items = cc.record(receipt)
        if folder != cc.OUT:
            items = items['sha256']
        expected = ['plan.json','started.json','timing.csv']
        expected += ['contrasts.csv','object_errors.npz'] if folder == cc.OUT else ['errors.npz']
        base.checked(folder, items, expected)
        files.update((name+'/'+k, items[k]) for k in expected)
    for name in ('manifest.json','errors.npz'):
        files['gpu/'+name] = run.digest(gpu/name)
    return files


def check_gpu(manifest,original,arrays):
    """Check the GPU record axes as well as the pins verified in center_compare."""
    require(manifest['sensors']==0 and manifest['batch']==cc.BATCH
            and manifest['metric']==original['metric']
            and sorted(manifest['tasks'])==sorted(arrays),'GPU panel protocol')
    plan = {}
    for task,(_,x) in arrays.items():
        require(manifest['shapes'][task]==[len(ex.NETS),*x.shape[1:]],'GPU dimensions')
        for model in ex.NETS:
            arm,budget = model.split('.')
            for seed in SEEDS:
                plan[f'{task}.{arm}.{seed}.{budget}'] = task,model,seed
    require(set(manifest['records'])==set(plan) and sorted(manifest['prediction_order'])==sorted(plan),
            'GPU record coverage')
    for key,(task,model,seed) in plan.items():
        row = manifest['records'][key]
        require((row['task'],row['model'],row['seed'])==(task,model,seed),'GPU panel identity')


def check_prior(system, names, errors):
    """Numerical cross-check of primal and dual ridge on saved errors only."""
    a, b = (errors[names.index(m)] for m in ('no_pool','dual_fixed'))
    diff = np.abs(a-b)
    worst = float(diff.max())
    require(np.all(diff <= ATOL+RTOL*np.abs(b)),
            f'{system} no_pool and dual_fixed disagree, maximum error difference {worst:.9g}')
    return worst


def load(gpu):
    """Keep the original loader's interface, checks, model order and units."""
    arrays, timings = base.load(gpu)
    original = cc.record(cc.OUT/'plan.json')
    atlas = cc.record(cc.OUT/'started.json')['atlas']
    groups = cc.record(ex.OUT/'complete.json')['groups']
    manifest = cc.record(gpu/'manifest.json')
    check_gpu(manifest,original,arrays)
    require(set(groups)==set(arrays) and all(cc.merge.SHA.fullmatch(h) for h in groups.values()),
            'object hashes')
    require(original['seeds']==list(SEEDS) and original['sensors']==0
            and original['reference_count']==16 and original['batch']==cc.BATCH
            and original['draws']==cc.DRAWS and original['bootstrap_seed']==cc.BOOT,
            'center protocol')
    for folder,pin in ((cc.OUT,ex.FIRST), (ex.OUT,base.EXT), (center_control.OUT,base.CONTROL)):
        require(cc.record(folder/'started.json')==dict(plan=pin,atlas=atlas),'base run identity')
    for t,(_,x) in arrays.items():
        cfg = original['tasks'][t]
        require([r['seed'] for r in cfg['references']]==list(SEEDS)
                and all(len(set(r['indices']))==16 for r in cfg['references'])
                and len(cfg['channels'])==x.shape[-1]-1
                and cfg['channels']==manifest['channels'][t],
                'reference or channel ordering '+t)
    for folder,arms,pin in ((center_geometry.OUT,center_geometry.ARMS,GEOMETRY),
                            (center_dual.OUT,center_dual.ARMS,DUAL)):
        done = cc.record(folder/'complete.json')
        base.checked(folder, done['sha256'], ['plan.json','started.json','timing.csv','errors.npz'])
        require(run.digest(folder/'plan.json')==pin,'unrecognized plan '+folder.name)
        plan = cc.record(folder/'plan.json')
        require(plan['extension']==base.EXT and plan['primary']==PRIMARY
                and plan['seeds']==list(SEEDS) and plan['arms']==list(arms)
                and plan['batches']==cc.BATCH and (pin!=DUAL or plan['parent']==GEOMETRY),
                'plan ordering or ancestry')
        require(done['groups']==groups and cc.record(folder/'started.json')==dict(plan=pin,atlas=atlas),
                'object order or Atlas receipt mismatch '+folder.name)
        needed = {(t,m,s) for t in arrays for m in arms for s in SEEDS}
        with (folder/'timing.csv').open(encoding='utf8',newline='') as f:
            for row in csv.DictReader(f):
                key = row['task'],row['model'],int(row['seed'])
                require(key in needed and key not in timings and cc.merge.SHA.fullmatch(row['sha256']),
                        'duplicate or unexpected prediction '+str(key))
                needed.remove(key)
                timings[key] = dict(fit_predict_cpu_s=float(row['cpu_seconds']),
                                    fit_predict_wall_s=float(row['seconds']))
        require(not needed,'incomplete prediction ledger '+folder.name)
        with np.load(folder/'errors.npz',allow_pickle=False) as data:
            require(sorted(data.files)==sorted(arrays),'wrong systems')
            for t,(names,x) in arrays.items():
                y = data[t]
                require(y.shape==(len(arms),*x.shape[1:]) and y.dtype.kind=='f'
                        and np.isfinite(y).all() and (y>=0).all(),'invalid errors '+t)
                arrays[t] = (names+list(arms),np.concatenate((x,y)))
    require(set(timings)=={(t,m,s) for t,(names,_) in arrays.items() for m in names for s in SEEDS}
            and all(np.isfinite(v) and v>=0 for row in timings.values() for v in row.values()),
            'missing or invalid timing')
    for t,(names,x) in arrays.items():
        require(len(set(names))==len(names),'duplicate arm')
        check_prior(t,names,x)
        require(np.allclose(x[...,0],np.sqrt(np.mean(x[...,1:]**2,axis=-1)),
                            rtol=1.e-10,atol=1.e-12),'inconsistent channel losses '+t)
    return arrays,timings


def contrast(system,names,errors,channels,n=cc.DRAWS):
    """Each draw uses the same seed multiplicities and object multiplicities for every arm."""
    m,s,g,c = errors.shape
    require((m,s,c)==(len(names),len(SEEDS),len(channels)+1),'incomplete panel')
    primary = names.index(PRIMARY)
    means = errors.mean((1,2))
    # A single center_compare.boot call shares draws across channels as well.
    values = errors.transpose(0,3,1,2).reshape(m*c,s,g)
    draws = base.boot(values,n).reshape(n,m,c)
    require(np.isfinite(draws).all() and draws.min()>0,'undefined relative gain')
    lo,hi = np.percentile(1.-draws[:,primary:primary+1]/draws,[2.5,97.5],axis=0)
    for k in range(c):
        for j,other in enumerate(names):
            if j==primary:
                continue
            a,b = errors[primary,:,:,k],errors[j,:,:,k]
            diff = b-a
            paired = diff.mean(1)
            row = dict(system=system,model=PRIMARY,control=other,
                       metric='rmse' if k==0 else f'channel{k-1}',
                       source_channel='' if k==0 else channels[k-1],
                       rmse=means[primary,k],control_rmse=means[j,k],
                       gain=1.-means[primary,k]/means[j,k],lo=lo[j,k],hi=hi[j,k],
                       seed_wins=int((paired>0).sum()),seed_ties=int((paired==0).sum()),
                       control_seed_wins=int((paired<0).sum()),seeds=s,
                       target_wins=int((diff.mean(0)>0).sum()),targets=g,
                       stable=bool((paired.sum()-paired>0).all()))
            for i,seed in enumerate(SEEDS):
                row[f'seed_{seed}_rmse'] = a[i].mean()
                row[f'seed_{seed}_control_rmse'] = b[i].mean()
            yield row


def summary(arrays,rows):
    lines = ['# Geometry response on the center appendix','',
             'Every row compares geometry with one control on the same objects and five '
             'reference panels of 16 exterior objects each. Targets have zero internal observations. '
             'The full unlabeled query mesh is available. GPU and CPU budgets differ. '
             'Timing and budget columns are in models.csv. This appendix is separate from Atlas.','',
             'Errors are means of per-object RMSE normalized by training channel standard deviations. '
             'Positive gain favors geometry. Gain equals one minus the ratio of the two means. '
             'The CSV reports fractions and the tables show percentages. '
             'The 95% intervals use 10,000 paired crossed bootstrap draws of panels and objects '
             'with seed 607. Intervals are unadjusted across comparisons. '
             'With only five panels, their coverage may be limited.','',
             'Wins count panels with strictly lower mean error. Ties count for neither arm. '
             'Individual panel means and object wins are in paired.csv. '
             'The stable flag requires a gain after each possible single-panel deletion.','',
             'The numerical check compares saved object errors, including each channel. '
             'The tolerance is 1e-6 plus 1e-6 times the absolute dual_fixed error. '
             'The two ridge implementations represent one control.','']
    for t,(names,x) in arrays.items():
        delta = check_prior(t,names,x)
        lines.extend([f'## {t} with {x.shape[2]} objects','',
                      f'no_pool and dual_fixed passed. Maximum absolute discrepancy was {delta:.6g}.',''])
        for k in range(x.shape[-1]):
            metric = f'channel{k-1}' if k else 'rmse'
            block = [r for r in rows if r['system']==t and r['metric']==metric]
            if k:
                label = block[0]['source_channel']
                lines.extend(['<details>',f'<summary>{metric} (source {label})</summary>',''])
            else:
                lines.extend(['### Overall RMSE',''])
            lines.extend(['| Control | Geometry | Control RMSE | Gain | Paired 95% CI | Wins |',
                          '|---|---:|---:|---:|---:|---:|'])
            for r in block:
                lines.append(f"| {r['control']} | {r['rmse']:.7g} | {r['control_rmse']:.7g} | "
                             f"{r['gain']:.3%} | [{r['lo']:.3%}, {r['hi']:.3%}] | "
                             f"{r['seed_wins']}/{r['seeds']} |")
            lines.append('')
            if k:
                lines.extend(['</details>',''])
    return '\n'.join(lines)


def compare(gpu,out):
    require(not out.exists(),'choose an unused output directory')
    before = inputs(gpu)
    arrays,timings = load(gpu)
    tasks = cc.record(cc.OUT/'plan.json')['tasks']
    models = base.panels(arrays,timings)
    columns = list(dict.fromkeys(key for row in models for key in row))
    models = [{k:r.get(k,'') for k in columns} for r in models]
    paired = [r for t,(names,x) in arrays.items() for r in contrast(t,names,x,tasks[t]['channels'])]
    text = summary(arrays,paired)
    require(inputs(gpu)==before,'input ledger changed')
    out.mkdir(parents=True,exist_ok=False)
    cc.table(out/'models.csv',models)
    cc.table(out/'paired.csv',paired)
    with (out/'summary.md').open('x',encoding='utf8') as f:
        f.write(text)
    files = ('models.csv','paired.csv','summary.md')
    cc.create(out/'complete.json',dict(inputs=before,sha256={k:run.digest(out/k) for k in files},
                                       code=run.digest(Path(__file__)),bootstrap=cc.BOOT,draws=cc.DRAWS))
    print('systems',len(arrays),'arms',len(models),'paired contrasts',len(paired))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',type=Path,required=True,help='GPU score directory with manifest.json and errors.npz')
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    with cc.threadpoolctl.threadpool_limits(limits=1):
        compare(a.gpu,a.out)
