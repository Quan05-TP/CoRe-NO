"""Predefined hard half-domain masks on disjoint dense validation object groups."""
from .hxldc_center import (np,Path,hashlib,json,argparse,perf_counter,paths,digest,
                           center,panel,PRIMARY,ARMS,SPECS,evaluate,reference,
                           error,pins as center_pins)
from . import block_bridge,block_range

SEEDS=(30203,30211,30223,30241,30253,30259,30269,30271,30293,30307,30313,30319)
HARD={'HX':('fixed','matched'),'LDC':('complement','object_bounded')}


def pins():
    extra=('hxldc_challenge','block_bridge','block_range','block_model')
    return dict(center_pins(),**{k:digest(Path(__file__).with_name(k+'.py')) for k in extra})


def partition(groups):
    rows=sorted(range(len(groups)),key=lambda i:hashlib.sha256(
        ('dense_v1|'+str(groups[i])).encode()).digest())
    if len(rows)<154:
        raise ValueError('insufficient audit objects')
    return rows[:96],rows[96:154]


def dataset(root,task):
    a,b,c=paths(root,task)
    _,nt,nv,nq,nc=SPECS[task]
    with np.load(a,allow_pickle=False) as train:
        x,q,y,g=(train[k] for k in ('x','q','y','group'))
    if len(q)!=nq or center(q).any() or len(set(g))!=nt:
        raise ValueError('bad reference layout')
    with np.load(b,allow_pickle=False) as sparse,np.load(c,allow_pickle=False) as dense:
        vg=dense['group']
        if len(set(vg))!=nv or set(g)&set(vg):
            raise ValueError('overlap')
        if not np.array_equal(vg,sparse['group']) or not np.array_equal(dense['x'],sparse['x']):
            raise ValueError('views disagree')
        first,rows=partition(vg)
        loc=dense['q']
        take=center(loc)
        if take.sum()!=nc:
            raise ValueError('center mismatch')
        z=panel(dense['x'][rows],loc[take])
        truth=dense['y'][rows][:,take].copy()
    return dict(panel(x,q),y=y),z,truth,y.std((0,1),dtype=float).clip(1.e-7),vg[rows],vg[first]


def half(train,query,seed,axis,upper,layout):
    keep=(train['q'][0,:,axis]>=.5)!=upper
    t=dict(train)
    for k in ('w','q','y'):
        t[k]=t[k][:,keep]
    s=reference(t,seed,layout)
    inside=np.flatnonzero((query['q'][0,:,axis]>=.5)==upper)
    # Sample 128 nodes by geometry alone. Include ties in the upper side.
    pick=inside[np.random.default_rng([7001,axis,int(upper)]).permutation(len(inside))[:128]]
    z=dict(query,q=query['q'][:,pick],w=np.full((len(query['q']),len(pick)),1./len(pick)))
    return s,z,pick


def run(root,out,task):
    out.mkdir(parents=True,exist_ok=False)
    layout,control=HARD[task]
    sources=paths(root,task)
    plan=dict(pins=pins(),task=task,hashes=[digest(f) for f in sources],
              seeds=SEEDS,layout=layout,arms=ARMS+(control,),primary=PRIMARY,
              target_positions=128,axes=[(i%2,(i//2)%2) for i in range(12)],
              sample='positions 97-154 under same hash ordering as hxldc_center',
              references=16,objects=58,cap_seconds=60,steps=320,sensors=0)
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    train,query,labels,sd,g,first=dataset(root,task)
    if set(g)&set(first):
        raise ValueError('reused main audit groups')
    for k,v in [('excluded_group_order',first),('group_order',g)]:
        (out/k).write_text(hashlib.sha256('|'.join(sorted(v)).encode()).hexdigest())
    with (out/'rows.jsonl').open('x') as f:
        for i,seed in enumerate(SEEDS):
            axis,upper=plan['axes'][i]
            start=perf_counter()
            s,z,take=half(train,query,seed,axis,upper,layout)
            truth=labels[:,take]
            elapsed={m:0. for m in plan['arms']}
            preds={m:[] for m in elapsed}
            for lo in range(0,len(g),16):
                sub={k:v[lo:lo+16] for k,v in z.items()}
                for m,value,dt in evaluate(s,sub,axis):
                    if m=='time_hxldc':
                        for k in ARMS[:4]:
                            elapsed[k]+=dt
                        continue
                    if dt is not None:
                        elapsed[m]+=dt
                    preds[m].append(value)
                compare=block_bridge.evaluate if control=='matched' else block_range.fit
                for m,value,info in compare(s,sub,0,axis):
                    if m==control:
                        elapsed[m]+=info['seconds']
                        preds[m].append(value)
                        break
            for m in plan['arms']:
                if not 0<elapsed[m]<=plan['cap_seconds']:
                    raise ValueError('time budget')
                value=np.concatenate(preds[m])
                if value.shape!=truth.shape:
                    raise ValueError('shape')
                avg,groups=error(value,truth,z['w'],sd,g)
                channel=np.sqrt((((value-truth)/sd)**2).mean(1)).mean(0)
                r=dict(task=task,seed=seed,axis=axis,upper=upper,model=m,
                       layout=layout,labels=s['y'].shape[1],count=len(take),
                       rmse=avg,groups=groups,channels=channel.tolist(),seconds=elapsed[m])
                f.write(json.dumps(r,allow_nan=False)+'\n')
            f.flush()
            print(task,seed,axis,upper,round(perf_counter()-start,3),flush=True)
    if pins()!=plan['pins'] or [digest(f) for f in sources]!=plan['hashes']:
        raise ValueError('source changed')
    (out/'complete').write_text('ok')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--task',choices=tuple(SPECS),required=True)
    a=p.parse_args()
    run(a.root,a.out,a.task)
