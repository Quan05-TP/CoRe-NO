"""Sparse reference fields to dense HXN/LDN development centers. Never opens test."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from time import perf_counter
import argparse
import hashlib
import json
import numpy as np
from . import hxldc_operator, identified
from .block_data import _sample
from .spatial_data import _compact
from .continuation import fit_reference, matrices, augmented, optimize, local_ridge, crossfit_extension
from .study import error
from .identified_run import pins as base_pins

SPECS={'HX':('HXN',1082,154,40,627),'LDC':('LDN',3159,790,42,841)}
SEEDS=(21001,21011,21023,21031,21059,21061,21067,21089,21101,21107,21121,21139)
LAYOUTS=('full','fixed','complement')
ARMS=('end_fold_point_wall','end_stretch_point_wall','fold_point_wall',
      'end_fold_block_wall','stack320','pooled320','adaptive','kernel','response')
PRIMARY=ARMS[0]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pins():
    other=['hxldc_center','hxldc_operator']
    return dict(base_pins(),**{name:digest(Path(__file__).with_name(name+'.py')) for name in other})


def paths(root,task):
    dense=SPECS[task][0]
    return [root/task/'train.npz',root/task/'val.npz',root/dense/'val.npz']


def center(q):
    return np.max(np.abs(q-.5),axis=-1)<=np.sqrt(.2)/2


def panel(x,q):
    n=len(x)
    return dict(x=np.pad(x,((0,0),(0,0),(0,8-x.shape[-1]))),
                xm=np.ones(x.shape[:2],bool),sx=np.zeros((n,0,2)),
                sy=np.zeros((n,0,1)),q=np.broadcast_to(q,(n,)+q.shape),
                w=np.full((n,len(q)),1./len(q)))


def load(root,task):
    a,b,c=paths(root,task)
    _,nt,nv,nq,nc=SPECS[task]
    with np.load(a,allow_pickle=False) as train:
        x,q,y,g=(train[k] for k in ('x','q','y','group'))
    if len(q)!=nq or center(q).any() or len(x)!=nt or len(set(g))!=nt:
        raise ValueError('unexpected sparse reference domain')
    with np.load(b,allow_pickle=False) as sparse, np.load(c,allow_pickle=False) as dense:
        vg=dense['group']
        if len(set(vg))!=nv or set(g)&set(vg):
            raise ValueError('validation leakage')
        X=dense['x']
        if not np.array_equal(vg,sparse['group']) or not np.array_equal(X,sparse['x']):
            raise ValueError('development views disagree')
        loc=dense['q']
        take=center(loc)
        if take.sum()!=nc:
            raise ValueError('unexpected center count')
        # Predeclared hash sample. No validation field is passed to an estimator.
        rows=sorted(range(len(vg)),key=lambda i:hashlib.sha256(
            ('dense_v1|'+str(vg[i])).encode()).digest())[:96]
        z=panel(X[rows],loc[take])
        labels=dense['y'][rows][:,take].copy()
    return dict(panel(x,q),y=y),z,labels,y.std((0,1),dtype=float).clip(1.e-7),vg[rows]


def reference(train,seed,layout):
    ix=np.random.default_rng(seed).permutation(len(train['x']))[:16]
    s={k:v[ix] for k,v in train.items()}
    if layout=='full':
        return s
    mask,_=_sample(s,s['w']>0,seed,layout)
    return _compact(s,mask)[0]


def conventional(s,z):
    t0=perf_counter()
    st=fit_reference(s,z,0)
    P,V,pooled=matrices(s,st,st['q'],True)
    Q,U,pooled_q=matrices(s,st,z['q'],False)
    extra=local_ridge(s,z,st,0)
    common=perf_counter()-t0
    for arm in ('stack320','pooled320','adaptive'):
        t=perf_counter()
        if arm=='adaptive':
            pred=crossfit_extension(P,Q,V,U,extra,st['truth'],st['w'],arm)
        else:
            a,b=(pooled,pooled_q) if arm=='pooled320' else (P,Q)
            weights=optimize(a,V,st['truth'],st['w'],arm,320)
            pred=np.einsum('knpc,kc->npc',augmented(b,U,'joint'),weights)
        pred=pred*st['sd']+st['mu']
        yield arm,pred,common+(perf_counter()-t)


def evaluate(s,z,axis):
    if set(z) != {'x','xm','q','w','sx','sy'} or z['sy'].size:
        raise ValueError('no target observations permitted')
    if not np.all(z['q']==z['q'][0]) or not center(z['q']).all() or center(s['q']).any():
        raise ValueError('interleaved regions or inconsistent grids')
    t0=perf_counter()
    for m,pred in hxldc_operator.predict(s,z,axis):
        if m in ARMS:
            yield m,pred,None
    yield 'time_hxldc',None,perf_counter()-t0
    yield from conventional(s,z)
    for m,pred,info in identified.evaluate(s,z,0):
        if m in ARMS:
            yield m,pred,info['seconds']


def run(root,out,task,seeds):
    out.mkdir(exist_ok=False,parents=True)
    paths0=paths(root,task)
    plan=dict(hashes=[digest(f) for f in paths0],pins=pins(),task=task,seeds=seeds,
              layouts=LAYOUTS,arms=ARMS,primary=PRIMARY,cap_seconds=60,objects=96,
              metric='per-object train-SD normalized RMSE, equal object mean',
              sample='lexicographically first 96 SHA256(dense_v1|group), val only',
              sensors=0,references=16,steps=320)
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    train,z,y,sd,g=load(root,task)
    assert len(set(g))==len(g)==96
    (out/'group_order').write_text(hashlib.sha256('|'.join(sorted(g)).encode()).hexdigest())
    with (out/'rows.jsonl').open('x') as f:
        for seed in seeds:
            for layout in LAYOUTS:
                start=perf_counter()
                s=reference(train,seed,layout)
                axis=seeds.index(seed)%2
                preds={m:[] for m in ARMS}
                elapsed={m:0. for m in ARMS}
                for i in range(0,len(g),16):
                    sub={k:v[i:i+16] for k,v in z.items()}
                    for name,val,dt in evaluate(s,sub,axis):
                        if name=='time_hxldc':
                            for m in ARMS[:4]:
                                elapsed[m]+=dt
                            continue
                        if dt is not None:
                            elapsed[name]+=dt
                        if val.shape!=y[i:i+16].shape or not np.isfinite(val).all():
                            raise ValueError('invalid prediction')
                        preds[name].append(val)
                for m in ARMS:
                    value=np.concatenate(preds[m])
                    avg,groups=error(value,y,z['w'],sd,g)
                    per_channel=np.sqrt((((value-y)/sd)**2).mean(1)).mean(0)
                    if not 0<elapsed[m]<=60:
                        raise ValueError('out of budget')
                    r=dict(task=task,seed=seed,layout=layout,axis=axis,model=m,
                           rmse=avg,groups=groups,channels=per_channel.tolist(),
                           labels=s['y'].shape[1],count=y.shape[1],seconds=elapsed[m])
                    f.write(json.dumps(r,allow_nan=False)+'\n')
                f.flush()
                print(task,seed,layout,round(perf_counter()-start,3),flush=True)
    if plan['pins']!=pins() or plan['hashes']!=[digest(f) for f in paths0]:
        raise ValueError('source changed')
    (out/'complete').write_text('ok')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--task',choices=tuple(SPECS),required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    a=p.parse_args()
    run(a.root,a.out,a.task,a.seeds)


if __name__=='__main__':
    main()
