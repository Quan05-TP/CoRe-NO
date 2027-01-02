"""Blind-safe development audit of budget accounting and matched validation scores.

Read only locked training assignments, their configs and completion records.
Partial mode prints a comparison only for a complete set of methods, seeds
and geometries. It never changes the production schedule or training process.
"""
from pathlib import Path
from collections import defaultdict
import statistics as st
import math,sys
import numpy as np
from manifest559 import config,locked,charged,TRACKS
from schedule554 import BP,PRESSURE,TASKS,CLOCKS,SEEDS,assign,read,order
from profiles512 import REGIMES
from effects import publish
from stage import sha

def inventory(home,track,final):
    items=locked(home)[track]
    root=home/('confirm555_'+track)
    out=[]
    for slot in range(8):
        signals=[]
        for j,u in enumerate(order(items,slot)):
            p=config(home,u)
            if not p.is_file():
                if final:raise FileNotFoundError(p)
                continue
            r=assign(home,u)
            path=root/f'job{slot}_{j:02d}.json'
            assert read(path)==r
            v=read(p)
            assert v['task']==r['task']and v['seed']==r['seed']and v['batch']==16
            assert v['seconds']==r['allocated']and v['limit']==r['updates']
            assert v.get('arm',v.get('method'))==r['arm']
            assert v['steps']>0 and v['train']>0 and v['parameters']>0
            s=charged(r,v)
            elapsed=s['train_seconds']+s['setup_seconds']
            if s['cap']:
                overshoot=elapsed-s['allocated']
                assert v['charge_setup'] and -.02<=overshoot<=8.
            else:
                assert not v['charge_setup']and v['steps']==r['updates']
                overshoot=None
            k=r['task'],r['clock'],r['seed'],r['method']
            score=(dict(validation=v['rmse']) if track=='bp' else
                   {name:v['scores'][name]['relative']for name in REGIMES})
            assert all(math.isfinite(x)and x>=0. for x in score.values())
            out.append((k,dict(s,overrun=overshoot,**score)))
            signals.append(dict(k=j,digest=sha(p),setup=sha(path)))
        if final:
            assert read(root/f'end{slot}.json')==dict(track=track,slot=slot,items=signals)
    assert len(dict(out))==len(out)
    return dict(out)

def aggregate(rows,track,final=False):
    methods=BP if track=='bp'else tuple(PRESSURE)
    task_sets=[(t,)for t in TASKS] if track=='bp'else [tuple(TASKS[:2])]
    kinds=('validation',)if track=='bp'else REGIMES
    per=[]
    for tasks in task_sets:
        for clock in CLOCKS:
            seeds=[s for s in SEEDS if all((t,clock,s,m)in rows for t in tasks for m in methods)]
            if final:assert len(seeds)==3
            if not seeds:continue
            for m in methods:
                group=[rows[t,clock,s,m]for t in tasks for s in seeds]
                stat=lambda k:st.mean(a[k]for a in group)
                err=np.array([[a[k] for k in kinds]for a in group])
                q=err.mean(1)
                per.append(dict(track=track,tasks='_'.join(tasks),clock=clock,method=m,seeds=len(seeds),
                    mean=float(q.mean()),minimum=float(q.min()),maximum=float(q.max()),
                    updates=stat('updates_done'),setup=stat('setup_seconds'),train=stat('train_seconds'),
                    accounted=stat('charge_without_rounding'),max_excess=max((a['overrun']for a in group
                       if a['overrun'] is not None),default=''),parameters=stat('parameters'),
                    **dict(zip(kinds,err.mean(0).tolist()))))
            summary=sorted(per[-len(methods):],key=lambda r:r['mean'])
            print(track,*tasks,clock,len(seeds),'seed(s)',*[f"{r['method']}={r['mean']:.6f}"for r in summary],flush=True)
    return per

def main(home,track,final):
    assert __debug__ and track in TRACKS
    table=inventory(home,track,final)
    timed=[r for r in table.values() if r['cap']]
    print('records',track,len(table),'time',len(timed),'worst overrun',
          round(max((a['overrun']for a in timed),default=0.),4),flush=True)
    per=aggregate(table,track,final)
    if final:
        assert len(table)==96 and len(timed)==48
        path=home/'validation570'
        path.mkdir(exist_ok=True)
        publish(path/(track+'.csv'),per)
        publish(path/(track+'_details.csv'),[v for k,v in sorted(table.items())])

if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('partial','final')
    main(Path(sys.argv[1]),sys.argv[2],sys.argv[3]=='final')
