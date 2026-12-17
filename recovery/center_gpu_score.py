"""Score the independent 16-reference GPU study after both freezes.

Run alongside center_gpu.py from the Atlas working directory with src_gg on
PYTHONPATH and one visible A800. The training packages stay unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
import torch

if __package__:
    from . import center_gpu as gpu
else:
    import center_gpu as gpu

from atlas import episodes, run

check = gpu.check
TASKS, SEEDS = gpu.TASKS, gpu.SEEDS
MODELS = tuple(f'{m}.{b}' for b in gpu.MODES for m in gpu.MODELS)
BATCH = 16


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        check(len(pairs)==len(obj), 'duplicate key in '+str(path))
        return obj
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def formal_gate(complete, atlas):
    """Bind the live audit, inputs and lock to the verified formal archive."""
    rec = read(complete)
    check((rec['fits'],rec['scores'])==(1321,925), 'incomplete formal run')
    archive = Path(rec['archive'])
    audit = Path(rec['review'])/'audit.json'
    check(archive.stat().st_size==rec['bytes'] and run.digest(archive)==rec['sha256'],
          'changed formal archive')
    a = read(audit)
    check(all(a.get(k) is True for k in ('files_present','lock','freeze')) and
          isinstance(a.get('failure_logs'),list) and
          all(type(a.get(k)) is bool for k in ('migration_log','imports_log')),
          'incomplete mechanism audit')
    for name,n in [('done',1321),('scored',925),('scores',925)]:
        check(a.get(name)==dict(expected=n,present=n,missing=[],unexpected=[]),
              'incomplete audit coverage '+name)
    lock = read(atlas/'lock.json')
    rows = run.manifest()
    ids = [r['id'] for r in rows]
    fits = {r['id'] for r in rows if r['stage']=='fit'}
    check(lock['smoke']==0 and lock['ids']==ids and set(read(atlas/'freeze.json'))==set(ids)
          and set(lock['inputs'])==set(episodes.TASKS), 'formal lock mismatch')
    check(lock['manifest']==a['manifest']==run.digest(run.MATRIX) and
          run.digest(atlas/'lock.json')==a['lock_sha256'] and
          run.digest(atlas/'freeze.json')==a['freeze_sha256']==rec['freeze'],
          'formal pins changed')
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        check(len(names)==len(z.namelist()), 'duplicate archive entry')
        check(z.read('review/audit.json')==audit.read_bytes() and
              sha(z.read('run_gg/lock.json'))==a['lock_sha256'] and
              sha(z.read('run_gg/freeze.json'))==a['freeze_sha256'] and
              not z.read('run_gg/report/issues.txt').strip(), 'audit archive mismatch')
        for sub,keys,ext in [('done',ids,'json'),('scored',fits,'json'),('scores',fits,'csv')]:
            prefix = 'run_gg/'+sub+'/'
            check({n for n in names if n.startswith(prefix)}=={prefix+k+'.'+ext for k in keys},
                  'formal archive coverage '+sub)
    return lock, dict(complete=rec,complete_sha256=run.digest(complete),
                      audit=a,audit_sha256=run.digest(audit))


def frozen_gate(args, lock):
    """Require an existing freeze. Never ask the trainer to create one."""
    out = args.out
    freeze, policy = out/'freeze.json', out/'policy.json'
    frozen = read(freeze)
    config = read(policy)
    check(frozen['policy']==run.digest(policy), 'unbound policy')
    plan = gpu.policy(args.plan,args.root,out)
    check(config['atlas']==lock['code'] and plan['batch']==BATCH and plan['sensors']==0 and
          plan['reference_count']==16 and set(plan['tasks'])==set(TASKS), 'code or plan mismatch')
    inventory = {gpu.key(t,m,s,b) for t in TASKS for m in gpu.MODELS
                 for s in SEEDS for b in gpu.MODES}
    records = frozen['records']
    check(len(inventory)==160 and set(records)==inventory and
          {p.stem for p in out.glob('*.pt')}==inventory, 'incomplete or foreign weight inventory')
    for k,r in records.items():
        check(read(out/(k+'.json'))==r and r['key']==k and
              r['weight']==run.digest(out/(k+'.pt')), 'changed fit '+k)
        check(all(type(r[field]) is int and r[field]>0 for field in ('steps','params','peak'))
              and math.isfinite(r['loss']) and math.isfinite(r['seconds']) and r['seconds']>0,
              'invalid fit '+k)
        check(r['steps']==gpu.STEPS if k.endswith('.updates')
              else gpu.SECONDS<=r['seconds']<gpu.SECONDS+3, 'budget mismatch '+k)
    stamps = dict(freeze_sha256=run.digest(freeze),policy_sha256=run.digest(policy),
                  plan_sha256=gpu.PIN,trainer_sha256=config['code'],score_sha256=run.digest(__file__))
    return plan,records,stamps


def order():
    """Use center_confirm's within-seed permutation. Array axes remain fixed."""
    for task in TASKS:
        for seed in SEEDS:
            for name in np.random.default_rng(seed).permutation(MODELS).tolist():
                model,budget = name.split('.')
                yield task,seed,name,gpu.key(task,model,seed,budget)


def paths(root, task, part, spec, provenance):
    folder = root/task/part
    names = [f'{i:05d}.npz' for i in range(spec['groups'])]
    pins = provenance['samples_sha256'][part]
    check(sorted(pins)==names==sorted(p.name for p in folder.glob('*.npz')),
          'unexpected object inventory '+task+'/'+part)
    return [(folder/n,pins[n]) for n in names]


def sample(path, digest, fields):
    # The hash covers the opaque archive. NpzFile decodes only named members.
    raw = path.read_bytes()
    check(sha(raw)==digest, 'changed sample '+str(path))
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        check(len(data.files)==7 and set(data.files)=={'x','q','group','w','y','sx','sy'},
              'invalid sample members')
        return tuple(data[k] for k in fields)


def queries(files, spec):
    """Read only drivers, query locations and identity. No target measurements."""
    n,q,c = spec['y']
    check(n==len(files)==spec['groups'] and spec['q']==[q,2] and spec['x'][0]==n,
          'unexpected test layout')
    rows,groups = [],[]
    for path,digest in files:
        x,pos,group = sample(path,digest,('x','q','group'))
        check(group.shape==() and group.dtype.kind=='U' and str(group), 'bad group')
        check(x.shape==(spec['x'][1],8) and pos.shape==(q,2) and
              np.isfinite(x).all() and np.isfinite(pos).all() and
              np.all(np.max(abs(pos-.5),axis=1)<=np.sqrt(.2)/2) and
              (not rows or np.array_equal(pos,rows[0]['q'])), 'bad query geometry')
        groups.append(str(group))
        rows.append(dict(x=x,q=pos,w=np.ones(q,'f4'),y=np.zeros((q,c),'f4'),
                         sx=np.empty((0,2),'f4'),sy=np.empty((0,1),'f4')))
    check(len(set(groups))==n, 'duplicate test object')
    return rows,groups


def prepare(args, plan, lock):
    """Check selected reference files and recompute training-only scales first."""
    stats,files = {},{}
    for t in TASKS:
        path = args.root/t/'provenance.json'
        check(run.digest(path)==lock['inputs'][t], 'data pin '+t)
        p = read(path)
        spec = plan['tasks'][t]
        check(p['task']==t and p['prior_sha256']==spec['provenance_sha256'],'source '+t)
        files[t] = {part:paths(args.root,t,part,spec['splits'][part],p)
                    for part in ('train','test')}
        for i,s in enumerate(SEEDS):
            for j in spec['references'][i]['indices']:
                file,digest = files[t]['train'][j]
                check(run.digest(file)==digest,'reference changed '+str(file))
            _,stats[t,s] = gpu.refs(args.root,t,plan,s)
    return stats,files


def batches(rows,stats):
    for i in range(0,len(rows),BATCH):
        b,_,sy = episodes.pack(rows[i:i+BATCH],stats,episodes.support([]),gpu.DEV)
        yield episodes.reveal(b,sy,episodes.uniform(sy),acquisition=False)


def load_model(out, task, seed, name, k, rec):
    raw = (out/(k+'.pt')).read_bytes()
    check(sha(raw)==rec['weight'], 'weight changed during inference '+k)
    obj = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    check(obj['key']==k, 'foreign checkpoint '+k)
    gpu.train.seed_all(seed)
    net = gpu.build(task,name.split('.')[0])
    net.load_state_dict(obj['state'],strict=True)
    check(sum(p.numel() for p in net.parameters() if p.requires_grad)==rec['params'],
          'parameter count '+k)
    return net.eval()


@torch.inference_mode()
def predict(net,packed,stats):
    ym,ys = stats[:2]
    if gpu.DEV.type=='cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    values = torch.cat([net(batch)['mean'][...,:len(ym)] for batch in packed])
    if gpu.DEV.type=='cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    return values.cpu().numpy().astype('f8')*ys+ym, elapsed


def predict_all(tmp, out, plan, records, files, stats):
    ledger,groups = {},{}
    current = None
    for task,seed,name,k in order():
        spec = plan['tasks'][task]['splits']['test']
        if task not in groups:
            rows,groups[task] = queries(files[task]['test'],spec)
        if current!=(task,seed):
            current = task,seed
            packed = list(batches(rows,stats[current]))
        net = load_model(out,task,seed,name,k,records[k])
        pred,seconds = predict(net,packed,stats[current])
        del net
        check(list(pred.shape)==spec['y'] and np.isfinite(pred).all(),'invalid prediction '+k)
        path = tmp/(k+'.npy')
        with path.open('xb') as f:
            np.save(f,pred,allow_pickle=False)
        ledger[k] = dict(records[k],task=task,seed=seed,model=name,
                         inference_seconds=seconds,prediction_sha256=run.digest(path))
        print('predicted',len(ledger),k,round(seconds,3),flush=True)
    return ledger,groups


def losses(pred,y,sd):
    """Same float64 metric as fieldcv.center_confirm.losses, without its dependencies."""
    check(pred.shape==y.shape and sd.shape==(y.shape[-1],) and np.all(sd>0),'loss shape')
    mse = np.square((pred-y)/sd).mean(1)
    return np.sqrt(np.column_stack((mse.mean(1),mse)))


def labels(files, spec, expected=None):
    y = np.empty(spec['y'],dtype=np.float32)
    groups = []
    check(len(files)==len(y), 'missing labels')
    for i,(path,digest) in enumerate(files):
        value,group = sample(path,digest,('y','group'))
        check(value.shape==y.shape[1:] and value.dtype==y.dtype and np.isfinite(value).all(),
              'invalid label array')
        groups.append(str(group))
        y[i] = value
    check(len(set(groups))==len(y) and (expected is None or expected==groups),
          'changed object order')
    return y,groups


def read_losses(tmp, plan, files, groups, ledger):
    schedule = list(order())
    check(list(ledger)==[k for _,_,_,k in schedule], 'incomplete or unordered predictions')
    for _,_,_,k in schedule:
        check(run.digest(tmp/(k+'.npy'))==ledger[k]['prediction_sha256'],
              'prediction changed '+k)
    errors,scales = {},{}
    for t in TASKS:
        spec = plan['tasks'][t]['splits']
        train,ids = labels(files[t]['train'],spec['train'])
        check(set(ids).isdisjoint(groups[t]),'train/test overlap')
        sd = train.std((0,1),dtype=float).clip(1.e-7)
        scales[t] = sd.tolist()
        y,_ = labels(files[t]['test'],spec['test'],groups[t])
        a = np.empty((len(MODELS),len(SEEDS),len(y),1+y.shape[-1]),dtype=np.float64)
        for task,seed,name,k in schedule:
            if task!=t:
                continue
            raw = (tmp/(k+'.npy')).read_bytes()
            check(sha(raw)==ledger[k]['prediction_sha256'],'prediction changed '+k)
            pred = np.load(io.BytesIO(raw),allow_pickle=False)
            a[MODELS.index(name),SEEDS.index(seed)] = losses(pred,y,sd)
        check(np.isfinite(a).all(),'invalid errors '+t)
        errors[t] = a
    return errors,scales


def score(args):
    dest = args.out/'score'
    check(not dest.exists(),'already scored')
    check(torch.cuda.device_count()==1 and 'A800' in torch.cuda.get_device_name(0),
          'one visible A800 required')
    run.init_worker(0,1)
    lock,formal = formal_gate(args.complete,args.atlas)
    plan,records,stamps = frozen_gate(args,lock)
    stats,files = prepare(args,plan,lock)
    print('verified',len(records),'frozen models and formal audit',flush=True)
    with tempfile.TemporaryDirectory(dir=args.out,prefix='.score-') as scratch:
        tmp = Path(scratch)
        ledger,groups = predict_all(tmp,args.out,plan,records,files,stats)
        check(formal_gate(args.complete,args.atlas)==(lock,formal),'changed formal gate')
        check(frozen_gate(args,lock)==(plan,records,stamps),'changed weights or policy')
        digest = sha(encode(ledger))
        print('sealed',len(ledger),'predictions',digest,flush=True)
        values,scales = read_losses(tmp,plan,files,groups,ledger)
        stage = tmp/'score'
        stage.mkdir()
        with (stage/'errors.npz').open('xb') as f:
            np.savez_compressed(f,**values)
        manifest = dict(version=1,**stamps,formal=formal,models=list(MODELS),seeds=list(SEEDS),
                        groups_sha256={t:sha(encode(groups[t])) for t in TASKS},
                        tasks=list(TASKS),shapes={t:list(v.shape) for t,v in values.items()},
                        channels={t:plan['tasks'][t]['channels'] for t in TASKS},
                        metric=plan['metric'],train_sd=scales,batch=BATCH,sensors=0,
                        prediction_order=list(ledger),records=ledger,records_sha256=digest,
                        prediction_format='physical float64 npy, object / query / source channel',
                        inference_timing='synchronized forward and concatenation, inputs on GPU',
                        device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
                        cuda=torch.version.cuda,numpy=np.__version__,
                        errors_sha256=run.digest(stage/'errors.npz'))
        (stage/'manifest.json').write_bytes(encode(manifest))
        check(not dest.exists(), 'concurrent scoring')
        stage.rename(dest)
    print('complete',dest,run.digest(dest/'manifest.json'),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('center16b'))
    p.add_argument('--plan',type=Path,default=Path('center_plan.json'))
    p.add_argument('--root',type=Path,default=Path('data'))
    p.add_argument('--atlas',type=Path,default=Path('run_gg'))
    p.add_argument('--complete',type=Path,default=Path('gg129/complete.json'))
    args = p.parse_args()
    import fcntl
    check((args.out/'freeze.json').is_file(),'missing supplement freeze')
    # Network filesystems may require a writable descriptor for an exclusive lock.
    with (args.out/'score.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        score(args)


if __name__=='__main__':
    main()
