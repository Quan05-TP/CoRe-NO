"""Locked, one-use center appendix for HX and LDC, separate from Atlas."""
import os

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_var] = '1'

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter, process_time

import numpy as np
import scipy
import threadpoolctl

from atlas import merge, run
from . import block_bridge, continuation, hx_experiment, hxldc_center, ldc_confirm, ldc_profile

BASE = Path(__file__).resolve().parent
OUT = BASE.parents[1]/'outputs'/'response'/'hxldc'/'frozen_addendum'
SEEDS = (13, 29, 47, 71, 101)
ARMS = {
    'HX': ('no_mode', 'annulus', 'point', 'end_stretch_point_wall', 'matched', 'adaptive'),
    'LDC': ('lag_auto_pair', 'lag_auto_fixed3', 'lag_stretch', 'lag_stretch_inner',
            'lag_auto_smooth', 'end_auto_pair', 'lag_auto_uniform', 'object_bounded', 'adaptive'),
}
PROVENANCE = {
    'HX': 'b2c3303a65ff01fce6ce61d6e3242eb184916e9b8f22af0453feee6d0d52cb61',
    'LDC': '1ea19e0bc0a7383b424bbe0e9533927c0b5e30fd258048e6c349fa0e8517488d',
}
BATCH = 16
DRAWS = 10000
BOOT = 607
DATASETS = {'AR','CY','LDC','HX','EL','PO','Lake','Darcy','Transport'}
QUERY = {'x','xm','q','w','sx','sy'}
EQUIVALENT = [('lag_auto_pair', 'lag_auto_fixed3'), ('lag_stretch_inner','lag_auto_smooth')]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def record(path):
    def unique(pairs):
        d = dict(pairs)
        require(len(d)==len(pairs), 'duplicate JSON key')
        return d
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def create(path, value):
    with path.open('xb') as f:
        f.write(encode(value))


def pins():
    files = set(hx_experiment.pins()) | set(ldc_confirm.pins()) | {'__init__', 'center_confirm'}
    paths = [BASE/(k+'.py') for k in files]
    paths += [BASE.parent/'atlas'/(k+'.py') for k in ('__init__','merge','run')]
    return {p.relative_to(BASE.parent).as_posix(): run.digest(p) for p in paths}


def receipt_gate(atlas, audit):
    """Recheck the compact export. Raw scores were checked remotely by mechanism_review."""
    rows = run.manifest()
    ids = [r['id'] for r in rows]
    fits = {r['id'] for r in rows if r['stage']=='fit'}
    require(len(ids)==1321 and len(fits)==925, 'unexpected schedule')
    require(audit.name=='audit.json', 'require completed mechanism_review audit.json')
    a = record(audit)
    require(all(a.get(k) is True for k in ('files_present','freeze','lock')), 'incomplete audit')
    for name,n in [('done',1321),('scored',925),('scores',925)]:
        require(a.get(name)==dict(expected=n,present=n,missing=[],unexpected=[]), 'bad coverage '+name)
    stamp = dict(manifest=run.digest(run.MATRIX), lock_sha256=run.digest(atlas/'lock.json'),
                 freeze_sha256=run.digest(atlas/'freeze.json'))
    require(all(a.get(k)==v for k,v in stamp.items()), 'missing or changed freeze, lock or manifest')
    require(isinstance(a.get('failure_logs'),list) and
            all(type(a.get(k)) is bool for k in ('migration_log','imports_log')),
            'incomplete mechanism audit')
    lock, frozen = record(atlas/'lock.json'), record(atlas/'freeze.json')
    require(lock['ids']==ids and lock['smoke']==0 and lock['manifest']==a['manifest']
            and set(frozen)==set(ids), 'wrong freeze or diagnostic')
    require(set(lock['inputs'])==DATASETS and lock['code'] and all(
        merge.SHA.fullmatch(h) for pins in (lock['inputs'],lock['code']) for h in pins.values()),
        'bad data or code pins')
    for sub,keys in [('done',set(ids)),('scored',fits)]:
        have = {p.name for p in (atlas/sub).glob('*.json') if p.is_file()}
        require(have=={k+'.json' for k in keys}, 'unexpected or missing '+sub)
    done, common, scores = {}, {}, {}
    for row in rows:
        k = row['id']
        r = record(atlas/'done'/(k+'.json'))
        merge._row(r, row, done)
        bad = r.get('skipped_batches',[])
        require(isinstance(bad,list) and len(bad)<=3 and
                all(type(i) is int and 0<=i<r['steps'] for i in bad) and
                bad==sorted(set(bad)) and r.get('updates',r['steps'])==r['steps']-len(bad),
                'bad updates '+k)
        done[k] = r
        if row['track']=='exposure':
            require(500<=r['steps']<=5000 and not bad, 'bad exposure '+k)
            case = row['task'],row['seed']
            common[case] = min(common.get(case,5000),500*(r['steps']//500))
        if k in fits:
            rec = record(atlas/'scored'/(k+'.json'))
            require(rec['key']==k and merge.SHA.fullmatch(rec['score']), 'bad score receipt '+k)
            scores[k] = rec['score']
    for row in rows:
        k = row['id']
        expected = dict(done[k],path=f'weights/{k}.pt')
        if row['track']=='exposure':
            step = common[row['task'],row['seed']]
            h = frozen[k]['sha256']
            require(merge.SHA.fullmatch(h), 'bad checkpoint '+k)
            expected.update(sha256=h, shared_step=step, path=f'state/{k}.{step}.pt')
        require(expected==frozen[k], 'modified receipt '+k)
    return dict(stamp, audit_sha256=run.digest(audit), done=len(done), scored=len(scores),
                done_digest=sha(encode(done)), scored_digest=sha(encode(scores)),
                raw_csv_verification='remote mechanism_review only, local export contains receipts')


def read_arrays(raw, spec, fields):
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        require(set(data.files)=={'x','q','group','y'}, 'unexpected array inventory')
        arr = {k:data[k] for k in fields}
    for k,v in arr.items():
        if k=='group':
            require(v.shape==(spec['groups'],) and v.dtype.kind=='U' and
                    len(np.unique(v))==len(v), 'invalid or duplicate object')
        else:
            require(list(v.shape)==spec[k] and np.isfinite(v).all(), 'bad array '+k)
    return arr


def prepare_inputs(root):
    """The only data files opened here are provenance.json and train.npz."""
    cfg = {}
    training = {}
    for task in ARMS:
        folder = root/task
        path = folder/'provenance.json'
        meta = path.read_bytes()
        require(sha(meta)==PROVENANCE[task], 'unknown provenance '+task)
        prov = json.loads(meta)
        require(prov['task']==task and prov['smoke_only'] is False, 'bad task')
        splits = prov['splits']
        require(set(splits)=={'train','val','test'} and all(
            merge.SHA.fullmatch(r['sha256']) for r in splits.values()), 'missing split hash')
        raw = (folder/'train.npz').read_bytes()
        require(sha(raw)==splits['train']['sha256'], 'training bytes changed')
        a = read_arrays(raw,splits['train'],('x','q','y','group'))
        require(not hxldc_center.center(a['q']).any(), 'reference in missing block')
        train = dict(hxldc_center.panel(a['x'],a['q']),y=a['y'])
        sd = a['y'].std((0,1), dtype=float).clip(1.e-7)
        training[task] = train,sd,a['group']
        refs = []
        for seed in SEEDS:
            ix = np.random.default_rng(seed).permutation(len(a['x']))[:16]
            item = dict(seed=seed, indices=ix.tolist(),
                        groups_sha256=sha(encode(a['group'][ix].tolist())))
            if task=='LDC':
                s = hxldc_center.reference(train,seed,'full')
                _,j = np.unique(s['q'].reshape(-1,2),axis=0,return_inverse=True)
                item['powers'] = ldc_profile.orders(s,j.reshape(s['w'].shape)).tolist()
                require(item['powers']==[0.,0.,1.] and not ldc_profile.one_sided(s['q']),
                        'changed geometry or power diagnostic')
            refs.append(item)
        cfg[task] = dict(provenance_sha256=PROVENANCE[task],splits=splits,
                         channels=prov['source_channels'], references=refs,
                         primary=ARMS[task][0], controls=list(ARMS[task][1:]))
    policy = dict(version=1, tasks=cfg, matrix_sha256=run.digest(run.MATRIX),
                  code=pins(),runtime=dict(python=sys.version.split()[0],numpy=np.__version__,
                      scipy=scipy.__version__,threadpoolctl=threadpoolctl.__version__),
                  threads=1, batch=BATCH, layout='full exterior', sensors=0,
                  query='all central test objects, original order', seeds=list(SEEDS),
                  axis='seed index modulo 2 for spatial controls',reference_count=16,
                  metric='mean per-object normalized RMSE over points and channels, train SD',
                  inference='paired crossed resampling of seed and object, percentile 95%, unadjusted',
                  draws=DRAWS, bootstrap_seed=BOOT, equivalent_ldc=EQUIVALENT,
                  timing='process CPU and wall seconds summed over refitted batches, no I/O or scores',
                  order='seeded model shuffle within each task and seed',
                  metric_channels='source_channels order, equal weights, no reordering',
                  simplex_steps=320, estimator_repetitions='refit per batch of target inputs',
                  addendum='local appendix only, separate information and compute from Atlas')
    return encode(policy),training


def prepare(root):
    content,_ = prepare_inputs(root)
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/'plan.json').open('xb') as f:
        f.write(content)
    with (OUT/'plan.sha256').open('x',encoding='ascii') as f:
        f.write(sha(content)+'\n')
    print('Prepared without opening validation or test arrays',sha(content))
    return sha(content)


def locked(root, expected):
    require(merge.SHA.fullmatch(expected), 'require published SHA-256')
    require({p.name for p in OUT.iterdir()}=={'plan.json','plan.sha256'}, 'used or foreign output')
    raw = (OUT/'plan.json').read_bytes()
    require(sha(raw)==expected==(OUT/'plan.sha256').read_text().strip(), 'plan pin mismatch')
    rebuilt,training = prepare_inputs(root)
    require(rebuilt==raw, 'unlocked code, inputs, protocol or runtime')
    return json.loads(raw),training

def target_inputs(root, plan, training):
    """Called only after consuming the one-use lock. No target y is decoded."""
    queries, buffers = {}, {}
    for task, spec in plan['tasks'].items():
        for split in ('val','test'):
            raw = (root/task/(split+'.npz')).read_bytes()
            entry = spec['splits'][split]
            require(sha(raw)==entry['sha256'], 'changed split '+task+'/'+split)
            if split=='val':
                vg = read_arrays(raw, entry, ('group',))['group']
            else:
                buffers[task] = raw
                a = read_arrays(raw, entry, ('x','q','group'))
        groups = np.concatenate([training[task][2], vg, a['group']])
        require(len(np.unique(groups))==len(groups), 'train/validation/test object overlap')
        require(hxldc_center.center(a['q']).all(), 'noncentral query')
        query = hxldc_center.panel(a['x'],a['q'])
        require(set(query)==QUERY and not query['sy'].size, 'unexpected target field')
        queries[task] = query
    return queries,buffers


def predict(task, model, s, z, axis):
    require(set(z)==QUERY and not z['sy'].size and not z['sx'].size and
            not hxldc_center.center(s['q']).any() and hxldc_center.center(z['q']).all(),
            'forbidden field or spatial overlap')
    require(model in ARMS[task], 'unregistered estimator')
    if model=='adaptive':
        # Evaluate only the requested arm, without charging other fits.
        state = continuation.fit_reference(s,z,0)
        p,v,_ = continuation.matrices(s,state,state['q'],True)
        q,u,_ = continuation.matrices(s,state,z['q'],False)
        extra = continuation.local_ridge(s,z,state,0)
        out = continuation.crossfit_extension(p,q,v,u,extra,state['truth'],state['w'],model)
        return out*state['sd'] + state['mu']
    if model=='object_bounded':
        # block_range's object_bounded is exactly matched plus support-range clipping.
        name,value,_ = next(block_bridge.evaluate(s,z,0,axis))
        require(name=='matched', 'changed matched estimator')
        y = s['y'][s['w']>0]
        return np.clip(value,y.min(0),y.max(0))
    if task=='HX':
        return hx_experiment.fit(s,z,axis,model)[0]
    return ldc_profile.predict(s,z,*ldc_confirm.ARMS[model])


def predict_all(tmp, training, queries):
    """All methods and seeds finish both systems before any truth is decoded."""
    timing = []
    for task, models in ARMS.items():
        train,_,_ = training[task]
        z = queries[task]
        shape = (*z['q'].shape[:2],train['y'].shape[-1])
        for i,seed in enumerate(SEEDS):
            s = hxldc_center.reference(train,seed,'full')
            order = np.random.default_rng(seed).permutation(models).tolist()
            for model in order:
                path = tmp/f'{task}-{seed}-{model}.npy'
                pred = np.lib.format.open_memmap(path,mode='w+',dtype='float64',shape=shape)
                elapsed = cpu = 0.
                for j in range(0,shape[0],BATCH):
                    sub = {k:v[j:j+BATCH] for k,v in z.items()}
                    start = perf_counter()
                    tick = process_time()
                    result = predict(task,model,s,sub,i%2)
                    cpu += process_time()-tick
                    elapsed += perf_counter()-start
                    require(result.shape==pred[j:j+BATCH].shape and np.isfinite(result).all(),
                            'invalid prediction '+model)
                    pred[j:j+BATCH] = result
                pred.flush()
                del pred
                timing.append(dict(task=task,seed=seed,model=model,seconds=elapsed,
                                   cpu_seconds=cpu,sha256=run.digest(path)))
                print(task,seed,model,'seconds',round(elapsed,2),flush=True)
    return timing


def losses(pred, y, sd):
    require(pred.shape==y.shape and sd.shape==(y.shape[-1],) and np.all(sd>0), 'loss shape')
    mse = np.square((pred-y)/sd).mean(1)
    return np.sqrt(np.column_stack((mse.mean(1),mse)))


def read_losses(tmp, timing, plan, training, buffers):
    expected = {(task,seed,m) for task,models in ARMS.items() for m in models for seed in SEEDS}
    keys = {(r['task'],r['seed'],r['model']) for r in timing}
    require(len(timing)==len(keys) and expected==keys,'incomplete prediction ledger')
    values = {}
    for task, models in ARMS.items():
        y = read_arrays(buffers[task],plan['tasks'][task]['splits']['test'],('y',))['y']
        a = np.empty((len(models),len(SEEDS),len(y),1+y.shape[-1]))
        for row in timing:
            if row['task']!=task:
                continue
            seed,model = row['seed'],row['model']
            path = tmp/f'{task}-{seed}-{model}.npy'
            require(run.digest(path)==row['sha256'], 'prediction changed')
            pred = np.load(path,allow_pickle=False)
            a[models.index(model),SEEDS.index(seed)] = losses(pred,y,training[task][1])
        require(np.isfinite(a).all(), 'invalid losses')
        if task=='LDC':
            for x,z in EQUIVALENT:
                require(np.array_equal(a[models.index(x)],a[models.index(z)]),
                        'expected equivalent estimator '+z)
        values[task] = a
    return values


def summary(task, values, timing, draws=DRAWS):
    """Crossed pairs, equal weight per seed and object. No arm selection."""
    m,s,n,c = values.shape
    models = ARMS[task]
    require((m,s)==(len(models),len(SEEDS)), 'incomplete comparisons')
    rng = np.random.default_rng(BOOT)
    boot = np.empty((draws,m,c))
    for start in range(0,draws,250):
        size = min(250,draws-start)
        seed_count = rng.multinomial(s,np.full(s,1./s),size=size)/s
        obj_count = rng.multinomial(n,np.full(n,1./n),size=size)/n
        boot[start:start+size] = np.einsum('bs,msnc,bn->bmc',seed_count,values,obj_count,
                                           optimize=True)
    avg = values.mean((1,2))
    require(avg.min()>0 and boot.min()>0, 'undefined relative gain')
    delta = 100*(1-boot[:,0:1]/boot)
    lo,hi = np.percentile(delta,[2.5,97.5],axis=0)
    for i,model in enumerate(models):
        rows = [r for r in timing if r['task']==task and r['model']==model]
        require(sorted(r['seed'] for r in rows)==list(SEEDS), 'missing paired run')
        for j in range(c):
            diff = values[i,:,:,j]-values[0,:,:,j]
            yield dict(task=task,primary=models[0],model=model,
                       metric='rmse' if not j else 'channel'+str(j-1),objects=n,seeds=s,
                       rmse=avg[i,j],primary_rmse=avg[0,j],
                       primary_gain_pct=100*(1-avg[0,j]/avg[i,j]),
                       paired_lo95=lo[i,j],paired_hi95=hi[i,j],
                       primary_seed_wins=int(np.sum(diff.mean(1)>0)),
                       primary_object_wins=int(np.sum(diff.mean(0)>0)),
                       mean_wall_seconds=np.mean([r['seconds'] for r in rows]),
                       mean_cpu_seconds=np.mean([r['cpu_seconds'] for r in rows]))


def table(path, rows):
    with path.open('x',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(root, atlas, audit, expected):
    plan,training = locked(root,expected)
    gate = receipt_gate(atlas,audit)
    with threadpoolctl.threadpool_limits(limits=1):
        check_threads()
        # Exclusive creation closes the race between two invocations. A failed
        # attempt after this line consumes the same lock as a successful one.
        create(OUT/'started.json',dict(plan=expected,atlas=gate))
        queries,buffers = target_inputs(root,plan,training)
        with tempfile.TemporaryDirectory(dir=OUT) as scratch:
            tmp = Path(scratch)
            timing = predict_all(tmp,training,queries)
            check_threads()
            require(plan['code']==pins() and run.digest(OUT/'plan.json')==expected,
                    'code or plan changed during fit')
            require(gate==receipt_gate(atlas,audit), 'Atlas export changed')
            values = read_losses(tmp,timing,plan,training,buffers)
        rows = [r for t in ARMS for r in summary(t,values[t],timing)]
        table(OUT/'contrasts.csv',rows)
        table(OUT/'timing.csv',timing)
        with (OUT/'object_errors.npz').open('xb') as f:
            np.savez_compressed(f,**values)
        receipt = {f:run.digest(OUT/f) for f in ('plan.json','started.json','contrasts.csv',
                                                 'timing.csv','object_errors.npz')}
        create(OUT/'complete.json',receipt)


def check_threads():
    info = threadpoolctl.threadpool_info()
    require(info and all(x['num_threads']==1 for x in info),'CPU thread limits not enforced')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(required=True,dest='action')
    p,q = [cmds.add_parser(name) for name in ('prepare','score')]
    for sub in (p,q):
        sub.add_argument('--root',type=Path,required=True)
    q.add_argument('--atlas-run',type=Path,required=True)
    q.add_argument('--audit',type=Path,required=True)
    q.add_argument('--plan-sha256',required=True)
    a = parser.parse_args()
    if a.action=='prepare':
        prepare(a.root)
    else:
        score(a.root,a.atlas_run,a.audit,a.plan_sha256)


if __name__=='__main__':
    main()
