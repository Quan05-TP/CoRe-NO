"""Audit in-panel ablations and compare new draws to fixed controls."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from .block_summary import gains,require


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def key(r):
    return (r['task'],r['width'],r['design'],r['anchors'])


def summary(path,history,fixed=()):
    require((path/'complete').read_text()=='ok','incomplete')
    plan=json.loads((path/'plan.json').read_text())
    seeds=list(map(str,plan['seeds']))
    require(len(set(seeds))==len(seeds) and plan['steps']==320 and plan['n']==16,'incorrect plan')
    rows=defaultdict(lambda:defaultdict(dict))
    population={}
    def check(r):
        s=r['seed']
        k=key(r)
        sig=tuple(r[i] for i in ('axis','upper','objects','groups'))
        require(population.setdefault((k,s),sig)==sig and 0<float(r['seconds_total'])<=60,
                'population or timing mismatch')
        a=r['arm']
        v=float(r['rmse'])
        require(a not in rows[k][s] and np.isfinite(v) and v>0 and s in seeds,'bad entry')
        rows[k][s][a]=v
    for r in read(path/'rows.csv'):
        check(r)
    require(set(rows)==set(history),'coverage')
    if fixed:
        for f in fixed:
            for r in read(f):
                require(r['arm']==history[key(r)]['best'],'baseline changed')
                check(r)
    for k,d in sorted(rows.items()):
        t,w,layout,a=k
        arm=plan['primary'][int(a)]
        ref=history[k]
        ctrl=ref['best']
        require(set(d)==set(seeds),'missing seeds')
        arms=set(d[seeds[0]])
        require(len(arms)==(16 if a=='0' else 48)+int(bool(fixed)) and
                all(set(j)==arms for j in d.values()),'missing methods')
        loss={m:np.array([d[s][m] for s in seeds]) for m in arms}
        idx=np.random.default_rng(129).integers(len(seeds),size=(10000,len(seeds)))
        x=loss[arm]
        row=dict(task=t,width=w,design=layout,anchors=a,nseeds=len(seeds),primary=arm,
                 rmse=x.mean(),control=ctrl)
        if fixed:
            row['control_rmse']=loss[ctrl].mean()
            gains(row,'baseline',x,loss[ctrl],idx)
        else:
            require(int(ref['seeds'])==len(seeds),'wrong panel')
            row['control_rmse']=float(ref['best_rmse'])
            row['baseline_gain']=100*(1-x.mean()/row['control_rmse'])
        for label,m in [('stretch',arm.replace('fold','stretch')),
                        ('block',arm.replace('point','block')),
                        ('no_wall',arm.replace('_wall','')),
                        ('mean',arm.replace('end_',''))]:
            row[label+'_rmse']=loss[m].mean()
            gains(row,label,x,loss[m],idx)
        yield row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--history',type=Path,required=True)
    a=p.parse_args()
    ref={key(r):r for r in read(a.history) if r['task'] in ('LDC','HX')}
    require(len(ref)==16,'missing comparison')
    for tag,files in [('driver18',()),('driver16',[a.root/(t+'_new.csv') for t in ('HX','LDC')])]:
        rows=list(summary(a.root/tag,ref,files))
        with (a.root/(tag+'.csv')).open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(tag,sum(r['baseline_gain']>0 for r in rows),len(rows))


if __name__=='__main__':
    main()
