"""Additional paired contrasts for a completed Atlas score export.

Run alongside mechanism_review.py, from the Atlas working directory:
    PYTHONPATH=src_gg python -B group_audit.py --run run_gg --out gg129/group_review

Only scoring receipts and model-independent study code are needed. Never open
an input dataset or checkpoint. Keep both scripts outside the frozen packages.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd

from atlas import report, run
if __package__:
    from atlas import mechanism_review as review
else:
    import mechanism_review as review


SEEDS = (13,29,47,71,101)
PUBLIC = tuple(report.PUBLIC)
TASKS = (*PUBLIC,'Lake','Darcy','Transport')
ABLATIONS = ('CY','EL','HX','Darcy','Transport')
SENSORS = {'AR':32,'CY':16,'Darcy':32,'Transport':32}
TWIN = ('Darcy','Transport')
RANKS = ('rank4','rank8','rank12','rank16','rank20')
VIEWS = ('uniform0','uniform4','uniform8','uniform16','noise1','noise5','half_outage')
CHANNELS = dict(HX=4,LDC=3)
METRICS = ('rmse','deep','mean_bias','channel0','channel1','channel2','channel3')
GROUPS = dict(AR=496,CY=100,HX=310,LDC=988,PO=256,EL=256,Lake=58,Darcy=256,Transport=256)
check = review.check


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def formal(root,complete,rows):
    rec = review.read(complete)
    archive = Path(rec['archive'])
    ap = Path(rec['review'])/'audit.json'
    check(rec['fits']==1321 and rec['scores']==925 and rec['bytes']==archive.stat().st_size and
          run.digest(archive)==rec['sha256'],'incomplete or changed formal archive')
    info,frozen = review.verify(root,rows)
    check(info==review.read(ap) and rec['freeze']==info['freeze_sha256'],'stale formal audit')
    with zipfile.ZipFile(archive) as z:
        check(len(z.namelist())==len(set(z.namelist())) and
              z.read('review/audit.json')==ap.read_bytes() and
              digest(z.read('run_gg/lock.json'))==info['lock_sha256'] and
              digest(z.read('run_gg/freeze.json'))==rec['freeze'] and
              not z.read('run_gg/report/issues.txt').strip(),'archive audit mismatch')
        comparisons = z.read('run_gg/report/comparisons.csv')
        scores = {}
        for row in rows:
            if row['stage']!='fit':
                continue
            key = row['id']
            raw = z.read('run_gg/scored/'+key+'.json')
            check(raw==(root/'scored'/(key+'.json')).read_bytes(),'changed score receipt '+key)
            scores[key] = json.loads(raw)['score']
    provenance = dict(complete_sha256=run.digest(complete),audit_sha256=run.digest(ap),
                      archive_sha256=rec['sha256'],lock_sha256=info['lock_sha256'],
                      freeze_sha256=rec['freeze'],manifest=info['manifest'],
                      comparisons_sha256=digest(comparisons))
    official = list(csv.DictReader(io.StringIO(comparisons.decode('utf-8-sig'))))
    return frozen,scores,official,provenance


def select(rows,frozen):
    """Only pre-test validation minima choose the control in each track."""
    candidates = defaultdict(lambda:defaultdict(dict))
    for row in rows:
        track,arm = row['track'],row['model']
        if row['stage']!='fit' or track not in ('single','heldout','ablate'):
            continue
        if track=='ablate' and arm!='NoCompression':
            continue
        for task in report._targets(row):
            cell = candidates[track,task][arm]
            seed = int(row['seed'])
            check(seed not in cell,'duplicate fit')
            cell[seed] = row['id']
    selected,champions = {},{}
    for (track,task),panel in candidates.items():
        check(all(sorted(cell)==list(SEEDS) for cell in panel.values()),'incomplete five-seed panel')
        if track=='ablate':
            names = ['NoCompression']
        else:
            def criterion(model):
                return np.mean([frozen[panel[model][s]]['val'] for s in SEEDS]),model
            champ = min((m for m in panel if m!='QPE'),key=criterion)
            champions[track,task] = champ
            names = ['QPE',champ]
        for name in names:
            selected[track,task,name] = panel[name]
    return selected,champions


def sites(task,view):
    if task not in SENSORS:
        return ''
    n = SENSORS[task]
    count = int(view[7:]) if view.startswith('uniform') else 16
    ids = list(range(0,n,n//count)) if count else []
    if view=='half_outage':
        ids = [i for i in ids if i>=n//2]
    return '|'.join(map(str,ids))


def cluster(df,task,view):
    """Keep entity/window multiplicities and point counts in the pairing key."""
    check(len(df)>0 and all((df[k].str.strip()!='').all() for k in ('group','entity')),
          'missing groups or entities')
    check((df['sites']==sites(task,view)).all(),'unequal observed sites '+task+'/'+view)
    check((df['policy']==('' if view in RANKS else 'uniform')).all(),'unexpected sensor policy')
    main = view=='main'
    metrics = ['rmse']
    if task in CHANNELS and main:
        metrics = list(METRICS[:3+CHANNELS[task]])
    if view in RANKS:
        metrics.append('field_drift')
    frame = df[['group','entity','points',*metrics]].copy()
    numeric = [*metrics,'points']
    frame[numeric] = frame[numeric].apply(pd.to_numeric,errors='raise')
    vals = frame[numeric].to_numpy(dtype=float)
    check(np.isfinite(vals).all() and np.all(vals>=0) and (frame.points>0).all()
          and (frame.points%1==0).all(),'invalid errors or point counts')
    if task in CHANNELS:
        expected = {'HX':627,'LDC':841}[task] if main else 256
        check((frame.points==expected).all(),'wrong central quadrature')
    if not main:
        check((frame.points<=256).all(),'wrong diagnostic population')
    # No node counts or sensor count are used as statistical weights.
    index = ['group','entity']
    entity = frame.groupby(index,sort=True)
    means = entity[metrics].mean()
    groups = means.groupby(level='group',sort=True).mean()
    expected = GROUPS[task] if main else 32
    check(len(groups)==expected,'wrong independent group count '+task+'/'+view)
    if task=='CY':
        check(len(means)==expected and (entity.size()==(16 if main else 1)).all(),
              'trajectory window mismatch')
    elif task in TWIN:
        check((entity.size()==1).all() and (means.groupby(level='group').size()==2).all(),
              'unpaired twin worlds')
    elif task=='Lake' and main:
        check(len(frame)==748 and frame.entity.nunique()==67,'wrong lake population')
    else:
        check(len(frame)==expected,'repeated object')
    inventory = frame[['group','entity','points']].sort_values(['group','entity','points'])
    signature = digest(inventory.to_csv(index=False,lineterminator='\n').encode())
    coverage = dict(groups=len(groups),entities=len(means),cases=len(frame),
                    min_points=int(frame.points.min()),max_points=int(frame.points.max()),
                    inventory_sha256=signature)
    return {k:groups[k].to_numpy(dtype=float) for k in metrics},coverage


def load(root,selected,scores):
    """Open each chosen score file once, including the shared flow fold."""
    requests = defaultdict(list)
    for (track,t,arm),cell in selected.items():
        for s,k in cell.items():
            requests[k].append((track,t,arm,s))
    data,coverage = {},{}
    columns = {'task','group','entity','points','layer','view','context','sites','policy',
               'field_drift',*METRICS}
    for k,targets in sorted(requests.items()):
        path = root/'scores'/(k+'.csv')
        raw = path.read_bytes()
        check(digest(raw)==scores[k],'changed score '+k)
        frame = pd.read_csv(io.BytesIO(raw),dtype=str,keep_default_na=False,
                            usecols=lambda c:c in columns)
        check(set(frame.columns)==columns,'score schema mismatch '+k)
        by_view = frame[frame.layer=='main'].groupby(['task','context','view'],sort=False)
        for track,t,arm,s in targets:
            views = ['main']
            if track=='single':
                if arm=='QPE':
                    views.extend(RANKS)
                if t in SENSORS:
                    views.extend(VIEWS)
            for context in (('0','16','64') if track=='heldout' else ('0',)):
                for view in views:
                    key = t,context,view
                    check(key in by_view.groups,'missing '+str(key)+' in '+k)
                    block,counts = cluster(by_view.get_group(key),t,view)
                    layout = (t,'full' if view=='main' else 'subset')
                    check(coverage.setdefault(layout,counts)==counts,'unpaired population '+k)
                    data[track,t,arm,s,context,view] = block
    return data,coverage


def array(data,task,method,metric='rmse',track='single',context='0',view='main'):
    return np.stack([data[track,task,method,s,context,view][metric] for s in SEEDS])


def clean(value):
    if isinstance(value,np.generic):
        value = value.item()
    return None if isinstance(value,float) and not np.isfinite(value) else value


def contrast(a,b,task,kind,left,right,metric,reps,seed=None):
    """Use the exact paired inference convention of atlas.report."""
    check(a.shape==b.shape and a.shape[0]==len(SEEDS),'unpaired arrays')
    if seed is None:
        seed = report._panel_seed(('group_audit',task,kind))
    [r] = report.paired([a,b],reps=reps,seed=seed)
    result = dict(task=task,kind=kind,left=left,right=right,metric=metric,
                  left_mean=r['qpe'],right_mean=r['rival_rmse'],groups=r['groups'],seeds=r['seeds'],
                  gain=r['gain'],lo95=r['lo95'],hi95=r['hi95'],p=r['p'],holm=None,
                  seed_wins=r['winning_seeds'],group_wins=int(np.sum(a.mean(0)<b.mean(0))),
                  robust_leave_seed=r['robust_leave_seed'])
    for i,s in enumerate(SEEDS):
        result[f'left_{s}'] = float(a[i].mean())
        result[f'right_{s}'] = float(b[i].mean())
    return {k:clean(v) for k,v in result.items()}


def difference(a0,a1,b0,b1,task,kind,left,right,reps):
    """Paired change in the two methods' RMSE gap. Positive favors the left."""
    x,y = a0-a1,b0-b1
    d = x-y
    s,n = d.shape
    check(s==5 and d.shape==x.shape==y.shape,'inconsistent intervention sample')
    rng = np.random.default_rng(report._panel_seed(('gap_change',task,kind)))
    draws = np.empty(reps)
    for start in range(0,reps,128):
        size = min(128,reps-start)
        sw = rng.multinomial(s,np.full(s,1./s),size=size)/s
        gw = rng.multinomial(n,np.full(n,1./n),size=size)/n
        draws[start:start+size] = np.einsum('bs,sn,bn->b',sw,d,gw,optimize=False)
    effect = float(d.mean())
    p = (1+int(np.sum(np.abs(draws-effect)>=abs(effect))))/(1+reps)
    lo,hi = np.quantile(draws,[.025,.975])
    return dict(task=task,kind=kind,left=left,right=right,groups=n,seeds=s,
                left_before=float(a0.mean()),left_after=float(a1.mean()),
                right_before=float(b0.mean()),right_after=float(b1.mean()),
                left_reduction=float(x.mean()),right_reduction=float(y.mean()),
                reduction_difference=effect,lo95=float(lo),hi95=float(hi),p=p,holm=None,
                left_worse_groups=int(np.sum(x.mean(0)<0)),right_worse_groups=int(np.sum(y.mean(0)<0)))


def adjust(rows):
    if rows:
        for r,p in zip(rows,report.holm([x['p'] for x in rows])):
            r['holm'] = float(p)
    return len(rows)


def analyze(data,champions,reps=10000):
    tables = {k:[] for k in ('main','no_compression','channels','rank','sensor',
                              'sensor_change','context','context_change')}
    for t in TASKS:
        rival = champions['single',t]
        q = array(data,t,'QPE')
        c = array(data,t,rival)
        seed = report._panel_seed(('single',t,'main','main','0'))
        tables['main'].append(contrast(q,c,t,'validation_winner','QPE',rival,'rmse',reps,seed))
        if t in ABLATIONS:
            no = array(data,t,'NoCompression',track='ablate')
            for method,other in [('QPE',q),(rival,c)]:
                tables['no_compression'].append(contrast(no,other,t,'refit','NoCompression',
                                                          method,'rmse',reps))
        if t in CHANNELS:
            for metric in METRICS[1:3+CHANNELS[t]]:
                a = array(data,t,'QPE',metric)
                b = array(data,t,rival,metric)
                tables['channels'].append(contrast(a,b,t,'field','QPE',rival,metric,reps))
                if t in ABLATIONS:
                    no = array(data,t,'NoCompression',metric,track='ablate')
                    for method,other in [('QPE',a),(rival,b)]:
                        tables['channels'].append(contrast(no,other,t,'field','NoCompression',
                                                           method,metric,reps))
        reference = array(data,t,'QPE',view='rank12')
        for view in RANKS:
            if view=='rank12':
                continue
            a = array(data,t,'QPE',view=view)
            row = contrast(a,reference,t,'same_weights',view,'rank12','rmse',reps)
            for column,rank in [('left',view),('right','rank12')]:
                row[column+'_drift_from_adaptive'] = float(
                    array(data,t,'QPE','field_drift',view=rank).mean())
            tables['rank'].append(row)
        if t in SENSORS:
            def panel(name,view):
                return array(data,t,name,view=view)
            # On these four systems only, uniform16 is the adaptive score
            # on the identical subsample, quadrature and observed sites.
            row = contrast(panel('QPE','uniform16'),reference,t,'same_weights',
                           'adaptive','rank12','rmse',reps)
            row['left_drift_from_adaptive'] = 0.
            row['right_drift_from_adaptive'] = float(
                array(data,t,'QPE','field_drift',view='rank12').mean())
            tables['rank'].append(row)
            for view in VIEWS:
                a,b = panel('QPE',view),panel(rival,view)
                tables['sensor'].append(contrast(a,b,t,view,'QPE',rival,'rmse',reps))
                if view=='uniform0':
                    continue
                before = 'uniform0' if view.startswith('uniform') else 'uniform16'
                tables['sensor_change'].append(difference(panel('QPE',before),a,
                    panel(rival,before),b,t,before+'->'+view,'QPE',rival,reps))
        if t in PUBLIC:
            other = champions['heldout',t]
            for before,after in [('0','16'),('16','64'),('0','64')]:
                pairs = []
                for name in ('QPE',other):
                    a,b = [array(data,t,name,track='heldout',context=i) for i in (before,after)]
                    pairs.extend((a,b))
                    tables['context'].append(contrast(b,a,t,name,after,before,'rmse',reps))
                tables['context_change'].append(difference(*pairs,t,before+'->'+after,
                                                           'QPE',other,reps))
    families = {}
    for name,rows in tables.items():
        if name=='main':
            rows = [r for r in rows if r['task'] in PUBLIC]
        families[name] = adjust(rows)
    return tables,families


def crosscheck(main,official,reps):
    """Compare reconstructed group statistics to the sealed primary table."""
    source = [r for r in official if r['track']=='single' and r['context']=='0' and
              r['layer']==r['view']=='main' and r['val_winner']=='True']
    lookup = {r['task']:r for r in source}
    check(len(lookup)==len(source)==len(main),'missing primary comparisons')
    for row in main:
        t = row['task']
        ref = lookup[t]
        check(ref['rival']==row['right'] and int(ref['groups'])==row['groups'] and
              int(ref['seeds'])==row['seeds'],'primary winner or groups '+t)
        fields = dict(qpe='left_mean',rival_rmse='right_mean',gain='gain')
        if reps==10000:
            fields.update(lo95='lo95',hi95='hi95',p='p')
            if t in PUBLIC:
                fields['holm'] = 'holm'
        for key,value in fields.items():
            check(np.isclose(float(ref[key]),row[value],rtol=1e-8,atol=1e-10),
                  'official comparison mismatch '+t+'/'+key)


def overview(tables):
    lines = ['# Supplemental group audit','',
             'The six public main comparisons reproduce the original test. '
             'All other contrasts here are exploratory. The comparator is the validation '
             'winner within its own track, held fixed across diagnostics.','',
             '|Task|Winner|Groups|QPE gain|NoCompression gain against winner|',
             '|---|---|---:|---:|---:|']
    for r in tables['main']:
        t = r['task']
        extra = [x for x in tables['no_compression'] if x['task']==t and x['right']==r['right']]
        no = format(extra[0]['gain'],'.2%') if extra else 'unavailable'
        lines.append(f"|{t}|{r['right']}|{r['groups']}|{r['gain']:.2%}|{no}|")
    lines.extend(['','## Reading the contrasts','',
                  'Gain is one minus left mean divided by right mean. Positive values favor '
                  'the left. Each table has its own Holm family, with only the six public '
                  'tasks included in the main family. Confidence intervals are unadjusted.','',
                  'NoCompression removes learned rank allocation and the distortion penalty '
                  'during training. LDC has no such refit. rank.csv instead compares fixed '
                  'ranks at inference on the same QPE weights. Fixed rank 12 uses the same '
                  'average rank as the adaptive allocation. AR, CY, Darcy and Transport '
                  'also have an adaptive uniform16 score on that identical subsample. '
                  'Drift measures output movement, '
                  'without establishing an improvement in accuracy.','',
                  'channels.csv uses full central fields. Deep error covers the deepest '
                  'quarter of quadrature mass. Mean bias is an absolute mean residual. '
                  'The channel indices follow the original scoring order.','',
                  'The rank and sensor tables use separate 32-group diagnostic subsets with '
                  'at most 256 queries and one window per cylinder trajectory. Both worlds '
                  'of each twin receive equal weight within the pair. Noise and half outage '
                  'use clean uniform16 as the reference.','',
                  'Context comparisons use the same held-out model, target objects and '
                  'sensor sites while changing the number of reference objects. Context '
                  'also changes normalization. The change tables report left reduction '
                  'minus right reduction in normalized RMSE units. A positive value means '
                  'larger improvement or smaller degradation for the left.','',
                  'The export has no window IDs, so the audit verifies multiplicities and '
                  'point counts for each entity. It cannot verify exact frame identities.'])
    return '\n'.join(lines)+'\n'


def generate(root,dest,complete=Path('gg129/complete.json'),reps=10000):
    root,dest,complete = Path(root),Path(dest),Path(complete)
    check(not dest.exists() and reps>=100,'choose a fresh destination and at least 100 draws')
    rows = run.manifest()
    frozen,scores,official,stamp = formal(root,complete,rows)
    selected,champions = select(rows,frozen)
    check(set(champions)=={('single',t) for t in TASKS}|{('heldout',t) for t in PUBLIC},
          'incomplete champion inventory')
    check({t for tr,t,m in selected if tr=='ablate'}==set(ABLATIONS),'ablation inventory')
    print('verified',len(scores),'score receipts',flush=True)
    data,coverage = load(root,selected,scores)
    print('paired',len(data),'views',flush=True)
    tables,families = analyze(data,champions,reps)
    crosscheck(tables['main'],official,reps)
    tables['coverage'] = [dict(task=t,population=layout,**v)
                          for (t,layout),v in sorted(coverage.items())]
    pins = {k:scores[k] for cell in selected.values() for k in cell.values()}
    stamp.update(score_sha256=pins,bootstrap_draws=reps,seeds=list(SEEDS),holm_families=families,
                 scripts={Path(p).name:run.digest(p) for p in (__file__,report.__file__,review.__file__)},
                 formal_reproduction='means, groups, winner and intervals' if reps==10000
                 else 'means, groups and winner only for non-default draws')
    dest.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/'audit'
        stage.mkdir()
        for name,table in tables.items():
            review.write_csv(stage/(name+'.csv'),table)
        (stage/'summary.md').write_text(overview(tables),encoding='utf8')
        stamp['output_sha256'] = {p.name:run.digest(p) for p in sorted(stage.iterdir())}
        (stage/'audit.json').write_bytes(encoded(stamp))
        stage.rename(dest)
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('run_gg'))
    p.add_argument('--complete',type=Path,default=Path('gg129/complete.json'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--draws',type=int,default=10000)
    a = p.parse_args()
    generate(a.run,a.out,a.complete,a.draws)
    print(a.out/'summary.md',flush=True)


if __name__=='__main__':
    main()
