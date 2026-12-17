"""Audit common spatial panels and compare two information budgets separately."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path
import numpy as np
from .block_summary import FIELDS, FAMILIES, read_runs, require, validate, gains
from . import anchor_controls
from .identified_run import pins, ARMS, ANCHORED

HISTORY = tuple(m for models in FAMILIES.values() for m in models)


def verify(row, base, anchored, cap):
    # Legacy validator expects exclusive timing, implicit in the new logs.
    validate(dict(row, exclusive=row['seconds']-row['common']), cap)
    m = row['metadata'].copy()
    if anchored:
        require(m.pop('anchor_k') == 1 and m.pop('anchor_rule') == 'nearest_block_boundary'
                and m.pop('anchor_points') == m['validation_objects']
                and m.pop('dropped_no_anchor') + m['validation_objects'] == m['pre_anchor_objects'],
                'bad sensor inventory')
        for key in ('groups','objects','points'):
            n = m.pop('pre_anchor_'+key)
            require(n >= m['validation_'+key], 'sensor panel grew')
            m['validation_'+key] = n
        for key in ('gap_min','gap_max','gap_median'):
            m[key] = base[key]
    require(m == base, 'different reference bank or population')


def read(paths, history):
    records = defaultdict(dict)
    identity = {}
    versions = pins()
    for path in paths:
        require((path/'complete').read_text().strip() == 'ok', 'incomplete run')
        plan = json.loads((path/'plan.json').read_text())
        anchored = plan['anchored']
        arms = ANCHORED if anchored else ARMS
        require(plan['code'] == versions and tuple(plan['arms']) == arms and plan['cap']==60
                and plan['primary']==('response_bounded' if anchored else 'response'),
                'source, method or budget mismatch')
        dims = [plan[k] for k in ('tasks','widths','designs','counts','seeds')]
        require(all(v and len(v)==len(set(v)) for v in dims), 'invalid schedule')
        expected = {((task,k,w,d,n,seed),arm) for task,w,d,n,seed in product(*dims)
                    if task!='Lake' or w==.5 for k in ((0,16) if task=='AR' else (0,))
                    for arm in arms}
        with (path/'rows.jsonl').open() as f:
            for line in f:
                r = json.loads(line)
                key, arm = tuple(r[k] for k in FIELDS), r['arm']
                case = anchored, key
                require((key,arm) in expected and arm not in records[case] and key in history,
                        'missing control or duplicate/extra record')
                expected.remove((key,arm))
                verify(r,history[key]['adaptive']['metadata'],anchored,plan['cap'])
                sig = tuple(r[k] for k in ('metadata','steps','atoms','common','layout_aligned',
                                            'shared_positions'))
                require(identity.setdefault(case,sig)==sig and r['atoms']>0, 'unpaired budgets')
                records[case][arm] = r
        require(not expected, 'missing rows')
    require(set(records)==set(product((False,True),history)), 'unpaired panels')
    return records


def add_controls(paths, records):
    extra = defaultdict(dict)
    for path in paths:
        plan = json.loads((path/'plan.json').read_text())
        require((path/'complete').read_text().strip()=='ok' and plan['cap']==60
                and tuple(plan['arms'])==anchor_controls.ARMS and plan['code']==anchor_controls.pins(),
                'wrong anchor control run')
        dims = [plan[k] for k in ('tasks','widths','designs','counts','seeds')]
        keys = {(task,k,w,d,n,seed) for task,w,d,n,seed in product(*dims)
                if task!='Lake' or w==.5 for k in ((0,16) if task=='AR' else (0,))}
        expected = set(product(keys,anchor_controls.ARMS))
        with (path/'rows.jsonl').open() as f:
            for line in f:
                r = json.loads(line)
                key, arm = tuple(r[k] for k in FIELDS),r['arm']
                require((key,arm) in expected and arm not in extra[key] and (True,key) in records,
                        'unexpected anchor control')
                expected.remove((key,arm))
                validate(dict(r,arm=arm.rsplit('_',1)[0]),60)
                require(r['metadata']==records[True,key]['kernel_none']['metadata'],
                        'unequal anchor populations')
                extra[key][arm] = r
        require(not expected, 'missing anchor control')
    require(set(extra)=={k for a,k in records if a}, 'missing anchor panel')
    for k, rows in extra.items():
        records[True,k].update(rows)


def summarize(records, history):
    cells = defaultdict(dict)
    for (a,k),rows in records.items():
        cells[(a,)+k[:-1]][k[-1]] = (rows if a else
            dict(rows, **{m:history[k][m] for m in HISTORY}))
    rng = np.random.default_rng(129)
    out = []
    for (a,*k),byseed in sorted(cells.items()):
        seeds = sorted(byseed)
        data = [byseed[s] for s in seeds]
        loss = {m:np.array([r[m]['rmse'] for r in data]) for m in data[0]}
        primary = 'response_bounded' if a else 'response'
        direct = 'kernel_bounded' if a else 'kernel'
        controls = [m for m in ANCHORED if m.startswith('kernel_')] + list(anchor_controls.ARMS) if a else [*HISTORY,'kernel']
        best = min(controls,key=lambda m:loss[m].mean())
        x = loss[primary]
        bank = min((m for m in controls if m.startswith('kernel')), key=lambda m:loss[m].mean())
        row = dict(anchors=int(a),**dict(zip(FIELDS[:-1],k)),seeds=len(seeds),
                   method=primary,rmse=x.mean(),max_rmse=x.max(),best=best,best_rmse=loss[best].mean())
        idx = rng.integers(len(seeds),size=(10000,len(seeds)))
        for name,m in [('best',best),('matched',direct),('bank',bank),('ablation','response_none' if a else 'contrast')]:
            gains(row,name,x,loss[m],idx)
        draws = np.minimum.reduce([loss[m][idx].mean(1) for m in controls])
        row['reselect_lo'],row['reselect_hi'] = np.percentile(100*(1-x[idx].mean(1)/draws),[2.5,97.5])
        for label,m in [('model',primary),('matched',direct),('best',best)]:
            row[label+'_sec'] = np.mean([r[m]['seconds'] for r in data])
        for m in loss:
            row['loss_'+m] = loss[m].mean()
        for axis in (0,1):
            for upper in (False,True):
                mask = np.array([r[primary]['metadata']['geometry']['axis']==axis and
                                 r[primary]['metadata']['geometry']['upper']==upper for r in data])
                col = 'axis%d_%s' % (axis,'upper' if upper else 'lower')
                row[col+'_n'] = int(mask.sum())
                if mask.any():
                    row[col+'_gain'] = 100*(1-x[mask].mean()/loss[best][mask].mean())
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ('runs','history','controls'):
        p.add_argument('--'+opt,nargs='+',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    for path in a.history:
        require(json.loads((path/'plan.json').read_text())['cap']==60, 'legacy budget mismatch')
    history = read_runs(a.history,primary='overlap')
    records = read(a.runs,history)
    add_controls(a.controls, records)
    rows = summarize(records,history)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    for i in (0,1):
        panel = [r for r in rows if r['anchors']==i]
        print(i,len(panel),[(k,sum(r[k]>0 for r in panel)) for k in
              ('matched_gain','matched_lo','best_gain','best_lo','reselect_lo')])


if __name__=='__main__':
    main()
