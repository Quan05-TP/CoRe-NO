"""Prospective paired center evaluation of a geometry-conditioned prior."""
from pathlib import Path
import argparse
import time
import tempfile
from . import center_extension as ex
from .center_extension import cc, run, require, np, SEEDS, BATCH
from .center_compare import EXT

from . import geometry_response as geo

OUT=ex.OUT.parent/'center_geometry'
ARMS=('geometry','no_memory','no_geometry','no_exchange','no_modes','no_pool','simple','no_higher')
OPTIONS=({},dict(memory=False),dict(geometry=False),dict(exchange=False),dict(modes=False),
         dict(pool=False),dict(simple=True),dict(higher=False))


def plan():
    modules=[Path(__file__),Path(geo.__file__),Path(ex.shared_center.__file__)]
    return dict(extension=EXT,arms=ARMS,options=OPTIONS,code={p.name:run.digest(p) for p in modules},
                budget='single CPU thread, same 16 training objects, complete unlabeled mesh',
                primary='geometry',comparison=['head or quadratic','history_inner_lift','all declared controls'],
                scope='geometry-informed hypothesis fixed before receipt of first test results',
                batches=BATCH,seeds=SEEDS)


def predict(s,z,arm):
    return geo.evaluate(s,z,**OPTIONS[ARMS.index(arm)])[0]


def score(root,atlas,audit,digest):
    cfg,train=ex.verify(root,EXT)
    raw=(OUT/'plan.json').read_bytes()
    require(cc.sha(raw)==digest and raw==cc.encode(plan()),'control plan mismatch')
    gate=cc.receipt_gate(atlas,audit)
    require({p.name for p in OUT.iterdir()}=={'plan.json'},'used control')
    with cc.threadpoolctl.threadpool_limits(limits=1), tempfile.TemporaryDirectory(dir=OUT.parent) as scratch:
        cc.check_threads()
        tmp=Path(scratch)
        cc.create(OUT/'started.json',dict(plan=digest,atlas=gate))
        queries,buf=cc.target_inputs(root,cfg,train)
        rows=[]
        for task,z in queries.items():
            for seed in SEEDS:
                s=cc.hxldc_center.reference(train[task][0],seed,'full')
                for arm in np.random.default_rng(seed+601).permutation(ARMS).tolist():
                    start=cpu=0.
                    parts=[]
                    for i in range(0,len(z['x']),BATCH):
                        batch={k:v[i:i+BATCH] for k,v in z.items()}
                        a,b=time.perf_counter(),time.process_time()
                        value=predict(s,batch,arm)
                        start+=time.perf_counter()-a
                        cpu+=time.process_time()-b
                        parts.append(value)
                    pred=np.concatenate(parts)
                    require(list(pred.shape)==cfg['tasks'][task]['splits']['test']['y']
                            and np.isfinite(pred).all(),'invalid control output')
                    path=tmp/f'{task}-{seed}-{arm}.npy'
                    np.save(path,pred,allow_pickle=False)
                    rows.append(dict(task=task,model=arm,seed=seed,sha256=run.digest(path),
                                     seconds=start,cpu_seconds=cpu))
                    print(task,seed,arm,round(start,3),flush=True)
        cc.check_threads()
        ex.verify(root,EXT)
        require(raw==cc.encode(plan()) and gate==cc.receipt_gate(atlas,audit),'code or audit changed')
        errors={}
        groups={}
        for t in queries:
            label=cc.read_arrays(buf[t],cfg['tasks'][t]['splits']['test'],['group','y'])
            y=label['y']
            groups[t]=cc.sha(cc.encode(label['group'].tolist()))
            a=np.full((len(ARMS),len(SEEDS),len(y),1+y.shape[-1]),np.nan)
            for r in rows:
                if r['task']!=t:
                    continue
                m,s=r['model'],r['seed']
                p=tmp/f'{t}-{s}-{m}.npy'
                require(run.digest(p)==r['sha256'],'prediction changed')
                a[ARMS.index(m),SEEDS.index(s)]=cc.losses(np.load(p,allow_pickle=False),y,train[t][1])
            require(np.isfinite(a).all(),'control incomplete')
            errors[t]=a
        cc.table(OUT/'timing.csv',rows)
        with (OUT/'errors.npz').open('xb') as f:
            np.savez_compressed(f,**errors)
        cc.create(OUT/'complete.json',dict(groups=groups,
                  sha256={f:run.digest(OUT/f) for f in ('plan.json','started.json','errors.npz','timing.csv')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['seal','score'])
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--atlas-run',type=Path)
    p.add_argument('--audit',type=Path)
    p.add_argument('--sha256')
    args=p.parse_args()
    if args.action=='seal':
        cc.locked(args.root,ex.FIRST)
        ex.verify(args.root,EXT)
        OUT.mkdir(exist_ok=False)
        cc.create(OUT/'plan.json',plan())
        print(run.digest(OUT/'plan.json'))
    else:
        score(args.root,args.atlas_run,args.audit,args.sha256)
