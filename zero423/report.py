"""Summaries are generated only from frozen held-out receipts."""
from collections import defaultdict
import csv,json
import numpy as np
from engine import dump,load


def summarize(root,rows):
    results=defaultdict(list)
    table=[]
    for row in rows:
        path=root/row['run']
        rec=load(path/'fit.json')
        score=load(path/'scores.json')
        views=score['views']
        for name,v in views.items():
            primary=v.get('core',v)
            val=min(s.get('score',s['validation'].get('error') if isinstance(s['validation'],dict) else np.inf)
                    for s in rec['history'])
            group_errors=primary['mse_by_group']
            if row['task']=='XC':
                # Darcy normalization changes with support count and seed.
                # The single-channel contrast must use a common physical scale.
                factor=(primary['physical_rmse'][0]/primary['error'])**2 if primary['error'] else 1.
                group_errors={k:[v[0]*factor] for k,v in group_errors.items()}
            results[(row['task'],name,row['method'])].append((val,group_errors))
            table.append([row['task'],row['method'],row['seed'],name,val,primary['error'],v['error'],
                          primary['groups'],rec['seconds'],rec.get('peak_bytes'),
                          json.dumps(primary['physical_rmse']),json.dumps(v.get('mean_relative_l2'))])
    with (root/'metrics.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['task','method','seed','view','validation','primary_nrmse','all_nrmse','groups','fit_wall_s','peak_bytes',
                    'primary_physical_rmse','all_mean_relative_l2'])
        w.writerows(table)
    pool={}
    for key,items in results.items():
        groups=sorted(items[0][1])
        if not all(sorted(x[1])==groups for x in items):raise ValueError('different groups')
        losses=np.array([[x[1][g] for g in groups] for x in items]).mean(axis=(0,2))
        pool[key]=(float(np.mean([s[0] for s in items])),groups,losses)
    paired={}
    rng=np.random.default_rng(20261213)
    for (task,view,m),(_,groups,model) in pool.items():
        if m!='P':continue
        competitors=[(v[0],k[2]) for k,v in pool.items() if k[:2]==(task,view) and k[2] not in ('P','S','I')]
        if not competitors:continue
        ref=min(competitors)[1]
        _,ids,base=pool[task,view,ref]
        if ids!=groups:raise ValueError('unpaired cases')
        ratios=[]
        for _ in range(100):
            ii=rng.integers(0,len(ids),size=(100,len(ids)))
            ratios.extend(np.sqrt(model[ii].mean(1)/np.maximum(1e-20,base[ii].mean(1))))
        paired[(task,view)]=(ref,float(np.sqrt(model.mean()/max(1e-20,base.mean()))),np.asarray(ratios))
    def stats(value,sample):
        return dict(reduction_pct=100*(1-value),bootstrap95_pct=np.quantile(100*(1-sample),[.025,.975]).tolist())
    out=dict(scope='Conditional paired group bootstrap, fixed fits, exploratory per-task intervals without multiplicity adjustment.',
             contrasts={t+'/'+v:dict(reference=ref,**stats(a,b)) for (t,v),(ref,a,b) in paired.items()})
    primary=[(k,'test') for k in ('LDC','HX','AR')]
    if all(k in paired for k in primary):
        out['three_task_primary']=stats(float(np.prod([paired[k][1] for k in primary])**(1/3)),
                   np.prod([paired[k][2] for k in primary],axis=0)**(1/3))
    dump(root/'summary.json',out)
