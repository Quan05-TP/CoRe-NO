"""Summarize paired development results with crossed group and reference resampling."""
from pathlib import Path
import json, csv, argparse
import numpy as np


def report(folder):
    plan=json.loads((folder/'plan.json').read_text())
    if not (folder/'complete').is_file():raise ValueError('unfinished')
    rows=[json.loads(t) for t in (folder/'rows.jsonl').read_text().splitlines()]
    if any(not a['within_cap'] for a in rows):
        raise ValueError('over budget')
    table=[]
    for t in plan['tasks']:
        for k in ([0,16] if t=='AR' else [0]):
            for n in plan['counts']:
                panel=[x for x in rows if (x['task'],x['sites'],x['n'])==(t,k,n)]
                values={}
                for a in plan['arms']:
                    data=sorted([x for x in panel if x['arm']==a],key=lambda x:x['seed'])
                    if [x['seed'] for x in data]!=sorted(plan['seeds']):raise ValueError('bad pairing')
                    values[a]=np.array([x['groups'] for x in data])
                    if not np.allclose(values[a].mean(1),[x['rmse'] for x in data]):raise ValueError('metric')
                main=values[plan['primary']]
                ns,ng=main.shape
                rng=np.random.default_rng(131)
                seeds=rng.integers(ns,size=(2048,ns))
                draws=rng.integers(ng,size=(2048,ng))
                for a,control in values.items():
                    if a==plan['primary']:continue
                    diff=main-control
                    res=[]
                    for start in range(0,len(draws),64):
                        ix=draws[start:start+64]
                        sampled=diff[:,ix].mean(2).T
                        res.extend(np.take_along_axis(sampled,seeds[start:start+64],axis=1).mean(1))
                    lo,hi=np.quantile(res,[.025,.975])
                    table.append(dict(task=t,sites=k,count=n,control=a,groups=ng,seeds=ns,
                        main=main.mean(),baseline=control.mean(),percent=100*(main.mean()/control.mean()-1),
                        wins=int((diff.mean(1)<0).sum()),delta=diff.mean(),low=lo,high=hi))
    with (folder/'summary.csv').open('w',newline='',encoding='utf8') as f:
        c=csv.DictWriter(f,fieldnames=table[0].keys())
        c.writeheader()
        c.writerows(table)
    for a in plan['arms']:
        selected=[x for x in rows if x['arm']==a]
        print(a, len(selected),round(sum(x['seconds'] for x in selected),4))
    for x in table:
        if x['control']=='stack320':
            print(x['task'],x['sites'],x['count'],round(x['percent'],3),x['wins'],
                  '%.3g %.3g'%(x['low'],x['high']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    report(parser.parse_args().folder)
