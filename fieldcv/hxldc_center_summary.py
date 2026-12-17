"""Validate and aggregate the two locked center audits, never select a winning arm."""
from .hxldc_center import (Path,argparse,json,np,SEEDS,SPECS,LAYOUTS,ARMS,
                           PRIMARY,pins,digest,paths)
from . import hxldc_challenge as audit
from . import hxldc_center_controls as controls
import csv
from itertools import product
from .block_summary import require


def inspect(path,root,task,hard):
    plan=json.loads((path/'plan.json').read_text())
    require((path/'complete').read_text()=='ok','incomplete')
    layout,extra=audit.HARD[task]
    seeds=audit.SEEDS if hard else SEEDS
    arms=ARMS+(extra,) if hard else ARMS
    layouts=(layout,) if hard else LAYOUTS
    require(plan['pins']==(audit.pins() if hard else pins()) and
            plan['hashes']==[digest(f) for f in paths(root,task)] and
            plan['task']==task and plan['seeds']==list(seeds) and
            plan['arms']==list(arms) and plan['primary']==PRIMARY and
            plan['cap_seconds']==60 and plan['steps']==320 and
            plan['objects']==(58 if hard else 96) and
            plan['references']==16 and plan['sensors']==0,'plan differs')
    expected=set(product(layouts,seeds,arms))
    cells={}
    labels={}
    with (path/'rows.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            k=r['layout'],r['seed'],r['model']
            require(k in expected,'unexpected or duplicate')
            expected.remove(k)
            i=seeds.index(r['seed'])
            y=np.array(r['groups'])
            require(r['task']==task and r['axis']==i%2 and
                    (not hard or r['upper']==(i//2)%2) and
                    len(y)==plan['objects'] and np.isfinite(y).all() and
                    (y>=0).all() and abs(y.mean()-r['rmse'])<1.e-10 and
                    r['count']==(128 if hard else SPECS[task][-1]) and
                    0<r['seconds']<=60 and r['labels']>0 and
                    labels.setdefault(k[:2],r['labels'])==r['labels'],'invalid panel')
            cells[k]=r
    require(not expected,'missing experimental rows')
    for l in layouts:
        block={m:[cells[l,seed,m] for seed in seeds] for m in arms}
        yield l,block


def extra(path,root,task,layout,block):
    out=path.parent/('check_'+task)
    files=paths(root,task)
    p=json.loads((out/'plan.json').read_text())
    m=audit.HARD[task][1]
    require(p['pins']==controls.pins() and p['task']==task and p['arm']==m and
            p['hashes']==[digest(f) for f in files] and
            (out/'complete').read_text().strip()=='ok' and
            (out/'group_order').read_bytes()==(path/'group_order').read_bytes(),
            'secondary control differs')
    with (out/'rows.jsonl').open() as f:
        selected=[r for r in map(json.loads,f) if r['layout']==layout]
    require(len(selected)==len(SEEDS),'missing control')
    for r,t in zip(selected,block[PRIMARY]):
        require(r['model']==m and 0<r['seconds']<=60 and
                len(r['groups'])==96 and abs(np.mean(r['groups'])-r['rmse'])<1.e-10 and
                all(r[k]==t[k] for k in ('task','seed','axis','layout','labels','count')),
                'unpaired control')
    return {m:selected}


def pair_info(x,y,s,g):
    a=x.mean(1)
    b=y.mean(1)
    ratio=lambda u,v:100*(1-u/v)
    d=ratio((s@x*g).sum(1),(s@y*g).sum(1))
    return dict(gain=ratio(a.mean(),b.mean()),seed_wins=int((a<b).sum()),
                object_wins=int((x.mean(0)<y.mean(0)).sum()),
                lo=np.quantile(d,.025),hi=np.quantile(d,.975))


def summarize(panel,task,layout,block):
    n=len(block[PRIMARY])
    ng=len(block[PRIMARY][0]['groups'])
    rng=np.random.default_rng(1701)
    s=rng.multinomial(n,np.ones(n)/n,10000)/n
    g=rng.multinomial(ng,np.ones(ng)/ng,10000)/ng
    losses={m:np.array([r['groups'] for r in rows]) for m,rows in block.items()}
    for model,rows in block.items():
        row=dict(panel=panel,task=task,layout=layout,model=model,seeds=n,groups=ng,
                 rmse=losses[model].mean(),seconds=np.mean([r['seconds'] for r in rows]))
        channel=np.mean([r['channels'] for r in rows],0)
        row.update({'ch'+str(i):v for i,v in enumerate(channel)})
        row.update(pair_info(losses[PRIMARY],losses[model],s,g))
        yield row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--with-extra',action='store_true')
    a=p.parse_args()
    rows=[]
    for task in SPECS:
        current=a.out/('center_'+task)
        hard=a.out/('challenge_'+task)
        require((current/'group_order').read_bytes()==(hard/'excluded_group_order').read_bytes(),
                'incompatible object order')
        for label,path in [('center',current),('challenge',hard)]:
            for layout,block in inspect(path,a.root,task,label=='challenge'):
                if a.with_extra and label=='center':
                    block.update(extra(path,a.root,task,layout,block))
                rows.extend(summarize(label,task,layout,block))
    name='center_extended.csv' if a.with_extra else 'center_summary.csv'
    with (a.out/name).open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
