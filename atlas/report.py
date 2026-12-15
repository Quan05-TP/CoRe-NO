"""Analyze the frozen atlas test export. Run: python -m atlas.report --out RUN.

The inference unit is a group, not a window, twin, sensor or mesh node.
Crossed bootstrap draws resample groups and seeds independently, reusing
both draws across every method in a panel. No test value chooses the
primary comparator; the test oracle is displayed separately.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PUBLIC = {'AR':'AirfRANS', 'CY':'MGN', 'LDC':'MIMONet', 'HX':'MIMONet',
          'EL':'OLBC', 'PO':'OLBC'}
METRICS = ['rmse','physical','deep','channel0','channel1','channel2','channel3',
           'coverage','width','crps','seconds','mse','physical0','physical1','physical2',
           'physical3','null_floor_mse','peak_distance','mean_bias','gain_observed',
           'gain_expected','gain_negative','peak_mem_mb','field_drift','points']
AXES = ['track','task','layer','view','context']
INDEX = ['task','layer','view','context','group','entity']


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.maximum.accumulate(p[order] * np.arange(len(p),0,-1)).clip(0,1)
    return adjusted


def paired(errors, reps=10_000, seed=129):
    """errors shape [model,seed,group], row 0 = QPE; lower is better."""
    values = np.asarray(errors, np.float64)
    m, s, g = values.shape
    if not np.isfinite(values).all() or (values < 0).any() or m < 2 or s*g == 0:
        raise ValueError('invalid paired panel')
    means = values.mean((1,2))
    rng = np.random.default_rng(seed)
    draws = np.empty((reps,m))
    for start in range(0,reps,128):
        n = min(reps-start,128)
        def weights(size):
            ix = rng.integers(size,size=(n,size)) + size*np.arange(n)[:,None]
            return np.bincount(ix.ravel(), minlength=n*size).reshape(n,size)/size
        w = weights(s)[:,:,None]*weights(g)[:,None,:]
        draws[start:start+n] = np.einsum('bsg,msg->bm',w,values,optimize=False)
    # Centered empirical-null two-sided p values of paired RMSE differences.
    delta = means[1:]-means[0]
    null = draws[:,1:] - draws[:,:1] - delta
    p = (1+(np.abs(null)>=np.abs(delta)).sum(0))/(1+reps)
    # Ratios are undefined if an opponent has zero error.
    ok = (draws[:,1:]>0).all(0) & (means[1:]>0)
    denom = np.where(ok,means[1:],np.nan)
    ratios = draws[:,:1] / np.where(ok,draws[:,1:],1.)
    ratios[:,~ok] = np.nan
    gain = 1-means[0]/denom
    lo,hi = np.quantile(1-ratios,[.025,.975],axis=0)
    upper = np.quantile(ratios,.95,axis=0)
    sd = ratios.std(0)
    fluctuates = ok & (sd>1e-14)
    radius = 0.
    if fluctuates.any():
        z = (1-ratios[:,fluctuates]-gain[fluctuates])/sd[fluctuates]
        radius = np.quantile(np.max(np.abs(z),axis=1),.95)
    err = values.mean(2)
    wins = (err[0]<err[1:]).sum(-1)
    loo = err.sum(1,keepdims=True)-err
    leave = (loo[0]<loo[1:]).all(1)
    result = []
    for i in range(m-1):
        row = dict(qpe=means[0], rival_rmse=means[i+1], gain=gain[i],
                   seeds=s, groups=g, winning_seeds=wins[i],
                   robust_leave_seed=bool(leave[i]) if s>1 else None,
                   lo95=lo[i],hi95=hi[i],sim_lo=gain[i]-radius*sd[i],
                   sim_hi=gain[i]+radius*sd[i],p=p[i],ratio_upper95=upper[i])
        if s<2 or g<2:
            for key in ('lo95','hi95','sim_lo','sim_hi','p','ratio_upper95'):
                row[key] = np.nan
        result.append(row)
    return result


def aggregate(path):
    """Average records within entity, entities within group, then groups equally."""
    frame = pd.read_csv(path, dtype={k:str for k in INDEX}, keep_default_na=False)
    for key in INDEX+['rmse']:
        if key not in frame or (frame[key].astype(str).str.strip()=='').any():
            raise ValueError(f'{path}: missing {key}')
    if frame.empty:
        raise ValueError(f'{path}: no scores')
    metrics = [k for k in METRICS if k in frame]
    frame[metrics] = frame[metrics].apply(pd.to_numeric,errors='coerce')
    if not np.isfinite(frame.rmse).all() or (frame.rmse<0).any():
        raise ValueError(f'{path}: nonfinite/negative error')
    null = frame[(frame.layer=='null') & (frame.view=='main')]
    if not null.empty:
        if not {'null_floor_mse','mse'}.issubset(null.columns):
            raise ValueError(f'{path}: missing null-world certificate')
        cert = null.groupby(['context','group'])[['null_floor_mse','mse']].mean()
        if not np.isfinite(cert.to_numpy()).all() or (
                cert.mse + 1.e-6*(1+cert.null_floor_mse) < cert.null_floor_mse).any():
            raise ValueError(f'{path}: null-world risk below theoretical lower bound')
    grouped = frame.groupby(INDEX,sort=True)
    entities = grouped[metrics].mean()
    entities['n_rows'] = grouped.size()
    for key, df in entities.groupby(level=INDEX[:4],sort=False):
        # Preserve the exact entity set and number of windows in each group.
        hashed = pd.util.hash_pandas_object(df['n_rows'].droplevel(INDEX[:4]))
        signature = hashlib.sha256(hashed.values.tobytes()).digest()
        clusters = df[metrics].groupby(level='group',sort=True).mean()
        rmse = clusters.rmse.to_numpy()
        tail = math.ceil(.1*len(rmse))
        summary = clusters.mean().to_dict()
        summary.update(groups=len(rmse), entities=len(df), cases=int(df.n_rows.sum()),
                       worst_decile=np.sort(rmse)[-tail:].mean())
        yield key, summary, signature, rmse


def _targets(row):
    if row['track']=='joint':
        return set(PUBLIC)
    if row['track']=='heldout':
        part = row['views_after_global_freeze'].split('targets=')[1].split(';')[0]
        return set(part.split('+'))
    return {row['task']}


def _panel_seed(key):
    return int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:4],'little')


def generate(root, matrix, partial=False, reps=10000, figures=True):
    root, matrix = Path(root),Path(matrix)
    destination = root/'report'
    destination.mkdir(exist_ok=True)
    ledger = root/'imports.json'
    runtimes = json.loads(ledger.read_text(encoding='utf8'))['track_runtimes'] if ledger.exists() else {}
    unmatched = {task for task, tracks in runtimes.items()
                 if 'joint' in tracks and tracks['single'] != tracks['joint']}
    (destination/'runtimes.json').write_text(json.dumps(runtimes, indent=2),encoding='utf8')
    with matrix.open(encoding='utf-8-sig', newline='') as f:
        rows = [x for x in csv.DictReader(f) if x['stage']=='fit']
    ids = {row['id'] for row in rows}
    if not ids or len(ids)!=len(rows):
        raise ValueError('missing or duplicate fits in matrix')
    expected = defaultdict(set)
    for row in rows:
        for task in _targets(row):
            expected[row['track'],task].add((row['model'],int(row['seed'])))
    validation = defaultdict(list)
    data = defaultdict(lambda:defaultdict(dict))
    summary, audit, issues = [],[],[]
    for row in rows:
        name, track, model, seed = row['id'], row['track'],row['model'],int(row['seed'])
        path = root/'scores'/(name+'.csv')
        valpath = root/'done'/(name+'.json')
        audit.append(dict(id=name,scores=path.is_file(),done=valpath.is_file()))
        if not (path.is_file() and valpath.is_file()):
            issues.append(f'{name}: missing fit or score')
            continue
        val = float(json.loads(valpath.read_text(encoding='utf-8-sig'))['val'])
        if not math.isfinite(val):
            raise ValueError(f'{name}: nonfinite validation error')
        main = set()
        targets = _targets(row)
        for key, stats, signature, errors in aggregate(path):
            task, layer, view, context = key
            if task not in targets:
                raise ValueError(f'{name}: unexpected task {task}')
            if view == 'main':
                main.add((task, context))
            panel = (track, *key)
            if seed in data[panel][model]:
                raise ValueError(f'{name}: repeated model/seed in {panel}')
            data[panel][model][seed] = (signature,errors)
            summary.append({**dict(zip(AXES,panel)), 'model':model,'seed':seed,
                            'val':val,**stats})
        for task in targets:
            validation[track,task,model].append(val)
            contexts = ['0','16','64'] if track=='heldout' else ['0']
            for ctx in contexts:
                if (task,ctx) not in main:
                    issues.append(f'{name}: missing main {task} context {ctx}')
    pd.DataFrame(audit).to_csv(destination/'coverage.csv',index=False)
    for key, panel in data.items():
        if key[3]!='main':
            continue
        actual = {(m,i) for m in panel for i in panel[m]}
        if actual!=expected[key[0],key[1]]:
            issues.append(f'{key}: incomplete main scores')
    (destination/'issues.txt').write_text('\n'.join(issues),encoding='utf8')
    if issues and not partial:
        raise ValueError(f'{len(issues)} coverage issues; see {destination}/issues.txt')
    if not summary:
        raise ValueError('no scores to report')
    seed_table = pd.DataFrame(summary)
    seed_table.to_csv(destination/'per_seed.csv',index=False)
    table = seed_table.groupby(AXES+['model'],as_index=False).mean(numeric_only=True).drop(columns='seed')
    table.to_csv(destination/'summary.csv',index=False)
    comparisons, acquisition = [],[]
    for key, panel in sorted(data.items()):
        track, task, layer, view, ctx = key
        if view not in ('main','active4'):
            continue
        anchor = panel.get('QPE')
        if track=='ablate':
            anchor = data.get(('single',task,layer,view,ctx),{}).get('QPE')
        if not anchor:
            continue
        rivals = {m:panel[m] for m in panel if m!='QPE'}
        if track=='joint':
            single = data.get(('single',task,layer,view,ctx),{}).get('QPE')
            if single and task not in unmatched:
                rivals['QPE_single'] = single
        if view=='active4':
            if track!='single':
                continue
            rivals = {}
            for (tr,t,l,v,c), other in data.items():
                if (tr,t,l,c)==(track,task,layer,ctx) and re.fullmatch(r'[A-Za-z_]+8',v):
                    for model in other:
                        if model!='QPE':
                            rivals[model+'@'+v] = other[model]
        seeds = sorted(anchor)
        signature = anchor[seeds[0]][0]
        stack, names = [],[]
        for m, results in [('QPE',anchor),*sorted(rivals.items())]:
            if sorted(results)!=seeds or any(results[s][0]!=signature for s in seeds):
                if not partial:
                    raise ValueError(f'{key}/{m}: seeds/groups/entities not paired')
                issues.append(f'{key}/{m}: unpaired, skipped')
                if m=='QPE':
                    stack = []
                    break
                continue
            stack.append(np.stack([results[s][1] for s in seeds]))
            names.append(m)
        if len(stack)<2:
            continue
        names = names[1:]
        valid = [m for m in names if m!='QPE_single']
        champion = None
        if valid and track!='ablate' and view=='main':
            champion = min(valid, key=lambda m: (np.mean(validation[track,task,m]),m))
        stats = paired(stack,reps,_panel_seed(key))
        best = min(valid,key=lambda m:stats[names.index(m)]['rival_rmse']) if valid else None
        for m, numbers in zip(names,stats):
            result = dict(**dict(zip(AXES,key)), rival=m, val_winner=m==champion,
                          test_oracle=m==best, **numbers)
            if view=='active4':
                result['noninferior'] = bool(result['ratio_upper95']<=1.01)
                acquisition.append(result)
            else:
                comparisons.append(result)
    primary = [r for r in comparisons if r['track']=='single' and r['layer']=='main'
               and r['task'] in PUBLIC and r['val_winner'] and r['context']=='0']
    if len(primary)==6 and not issues and not partial:
        for r,p in zip(primary,holm([r['p'] for r in primary])):
            r['holm'] = p
    (destination/'issues.txt').write_text('\n'.join(issues),encoding='utf8')
    pd.DataFrame(comparisons).to_csv(destination/'comparisons.csv',index=False)
    pd.DataFrame(acquisition).to_csv(destination/'noninferiority.csv',index=False)
    _write(destination,primary,comparisons,acquisition,partial,issues,reps,table,figures,unmatched)


def _write(destination,primary,comparisons,acquisition,partial,issues,reps,table,figures,unmatched=()):
    complete = len(primary)==6 and not issues and not partial
    lines = ['# Atlas results' if complete else '# Atlas diagnostics — incomplete, no confirmatory claims',
             '', f'{reps:,} paired resamples of seeds and groups. Ratios below one favor QPE.',
             'Comparisons use the validation winner. The test oracle is descriptive only.',
             'The six public main comparisons use Holm correction. Simultaneous intervals in',
             'comparisons.csv use the maximum standardized deviation within each task panel.',
             'Coverage and protocol compliance are separate; inspect coverage.csv and issues.txt.',
             '', '|Task|Comparator|QPE|Comparator RMSE|Reduction [95% interval]|Holm p|Wins|',
             '|---|---|---:|---:|---:|---:|---:|']
    for r in primary:
        lines.append('|{task}|{rival}|{qpe:.5g}|{rival_rmse:.5g}|{gain:.2%} '
                     '[{lo95:.2%}, {hi95:.2%}]|{padj:.4g}|{winning_seeds}/{seeds}|'
                     .format(**r,padj=r.get('holm',np.nan)))
    if unmatched:
        lines.extend(['', 'Joint versus single-task comparisons excluded for different training runtimes '
                      'on '+', '.join(sorted(unmatched))+'. See runtimes.json for details.'])
    if complete:
        source = defaultdict(list)
        for r in primary:
            source[PUBLIC[r['task']]].append(1-r['gain'])
        ratio = math.prod(math.prod(v)**(1/len(v)) for v in source.values())**(1/len(source))
        wins = [r['task'] for r in primary if r['gain']>=.05 and r['holm']<=.05]
        lines += ['',f'Source-balanced geometric mean error ratio: {ratio:.4f}.',
                  f'At least 5% gain with Holm p ≤ .05: {len(wins)}/6 ({", ".join(wins)}).',
                  f'Worst public gain: {min(r["gain"] for r in primary):.2%}.']
        joint = [r for r in comparisons if r['track']=='joint' and r['rival']=='QPE_single'
                 and r['layer']=='main' and r['context']=='0']
        if len(joint)==6:
            lines += [f'Joint QPE within 3% of single-task QPE: '
                      f'{sum(r["gain"]>=-.03 for r in joint)}/6.']
        held = {r['task']:1-r['gain'] for r in comparisons if r['track']=='heldout'
                and r['val_winner'] and r['layer']=='main' and r['context']=='16'}
        if set(held)==set(PUBLIC):
            flow = math.prod(held[t] for t in ['AR','CY','LDC'])**(1/3)
            lines += [f'Held-out context 16 error ratios: flow (geometric) {flow:.4f}; '
                      f'heat {held["HX"]:.4f}; solid {held["EL"]:.4f}; elliptic {held["PO"]:.4f}.']
    if acquisition:
        lines += ['', '## Four active vs eight rival readings', '',
                  'One-sided 95% ratio bounds. PASS requires that all *recorded* rival/strategy',
                  'comparisons in this panel meet 1.01 and that an active rival is present.',
                  'Verify strategy coverage separately. These are secondary tests.',
                  '', '|Task|Layer|Rivals and strategies|Worst upper bound|Result|',
                  '|---|---|---:|---:|---|']
        grouped = defaultdict(list)
        for r in acquisition:
            grouped[r['task'],r['layer']].append(r)
        for (task,layer),rows in grouped.items():
            upper = np.max([r['ratio_upper95'] for r in rows])
            active = any(r['rival'].endswith('@active8') for r in rows)
            status = 'PASS' if complete and active and upper<=1.01 else 'not established'
            lines.append(f'|{task}|{layer}|{len(rows)}|{upper:.4f}|{status}|')
    if 'null_floor_mse' in table and table.null_floor_mse.notna().any():
        null = table[(table.track=='single') & (table.layer=='null') & (table.view=='main')]
        lines += ['', '## Isolated cavity', '',
                  'Each scored pair passed the lower-bound check on standardized MSE. '
                  'Coverage is marginal 90% coverage over the entire domain.', '',
                  '|Task|Method|MSE|Lower bound|Coverage|','|---|---|---:|---:|---:|']
        for r in null.to_dict('records'):
            lines.append('|{task}|{model}|{mse:.5g}|{null_floor_mse:.5g}|{coverage:.3f}|'.format(**r))
    lines += ['', 'Inspect field_drift in summary.csv for order, partition and rank changes. '
              'Check full spatial fields and numerical convergence separately.']
    (destination/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    if figures:
        _plot(destination,table,pd.DataFrame(comparisons))


def _plot(destination,table,comp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(destination/(name+'.pdf'),bbox_inches='tight')
        plt.close(fig)

    if len(comp):
        public = comp[(comp.track=='single') & (comp.layer=='main') & comp.task.isin(PUBLIC)]
        if len(public):
            fig,axes = plt.subplots(2,3,figsize=(15,8))
            for (task,df),ax in zip(public.groupby('task'),axes.flat):
                df = df.sort_values('gain')
                color = np.where(df.val_winner,'#ba332c','#126486')
                ax.hlines(df.rival,100*df.sim_lo,100*df.sim_hi,color=color)
                ax.scatter(100*df.gain,df.rival,c=color)
                ax.axvline(0,color='#555555',lw=.8)
                ax.set_title(task)
                ax.set_xlabel('RMSE reduction (%)')
            fig.suptitle('Public comparisons: simultaneous 95% intervals; validation winner in red')
            save(fig,'public')
        held = comp[(comp.track=='heldout') & (comp.layer=='main') & comp.val_winner]
        if len(held):
            heat = held.pivot(index='task',columns='context',values='gain').reindex(columns=['0','16','64'])
            fig,ax = plt.subplots(figsize=(5,4))
            z = ax.imshow(100*heat.values,cmap='RdBu',vmin=-30,vmax=30)
            ax.set_xticks(range(3),heat.columns)
            ax.set_yticks(range(len(heat)),heat.index)
            ax.set_xlabel('Source examples')
            fig.colorbar(z,ax=ax,label='RMSE reduction (%)')
            save(fig,'heldout')
    main = table[(table.track=='single') & (table.context=='0')]
    curves = main[main.view.str.fullmatch(r'(active|uniform)[0-9]+')].copy()
    if len(curves):
        curves['strategy'] = curves.view.str.extract(r'([a-z]+)',expand=False)
        curves['count'] = curves.view.str.extract(r'(\d+)',expand=False).astype(int)
        panels = list(curves.groupby(['task','layer']))
        fig,axes = plt.subplots(math.ceil(len(panels)/2),2,squeeze=False,
                                figsize=(12,3.5*math.ceil(len(panels)/2)))
        for ((task,layer),df),ax in zip(panels,axes.flat):
            for (m,s),part in df.groupby(['model','strategy']):
                part = part.sort_values('count')
                ax.plot(part['count'],part.rmse,'-' if s=='active' else '--',
                        color='#ba332c' if m=='QPE' else '#126486',
                        alpha=1 if m=='QPE' else .26)
            ax.set_title(f'{task}: {layer}')
            ax.set(xlabel='Readings',ylabel='RMSE')
        fig.suptitle('Active (solid) vs uniform (dashed). QPE in red, other methods in blue')
        save(fig,'acquisition')
    effort = main[main.view=='main']
    if 'seconds' in effort and len(effort):
        panels = list(effort.groupby('task'))
        fig,axes = plt.subplots(math.ceil(len(panels)/3),3,squeeze=False,
                                figsize=(13,3.5*math.ceil(len(panels)/3)))
        for (task,df),ax in zip(panels,axes.flat):
            averaged = df.groupby('model')[['seconds','rmse']].mean()
            ax.scatter(averaged.seconds, averaged.rmse,
                       c=np.where(averaged.index=='QPE','#ba332c','#126486'))
            ax.set(title=task,xlabel='Mean seconds per case',ylabel='RMSE')
        save(fig,'efficiency')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--matrix',type=Path,default=Path(__file__).with_name('matrix.csv'))
    cli.add_argument('--partial',action='store_true',help='diagnostics only')
    cli.add_argument('--no-figures',action='store_true')
    args = cli.parse_args()
    generate(args.out,args.matrix,args.partial,figures=not args.no_figures)
