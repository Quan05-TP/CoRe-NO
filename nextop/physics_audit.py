"""Independent, known-equation controls for a sealed synthetic comparison.

Install coarse.py and this module before creating the nextop.holdout seal.
Before nextop.holdout score, record the digest printed by the first command.
After it finishes, verify the original score directory with the second command.

    python -B -m nextop.physics_audit predict --seal LOCK --sha256 LOCK_SHA --out PRED
    python -B -m nextop.physics_audit score --pred PRED --sha256 PRED_SHA --test TEST --out report.json

The optional second --sha256 cross-checks the independently recorded digest.
A local checksum alone cannot prove publication time or authorship. No training
states or learned-model scores are written into the physical-control report.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import tempfile

if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np
import scipy
import torch

from . import coarse, data, holdout as h, runner, synthetic
from .audit import canonical, finite, require, sha, validate


GRIDS = (16,24)
TAGS = ('all', *h.REGIMES)


def _lock(path, digest):
    """Trust the independently pinned plan, without opening queue or model files."""
    require(isinstance(digest,str) and len(digest)==64, 'seal digest required')
    lock, _ = h._json(path,digest)
    require(lock['version']==1 and lock['tasks']==list(h.TASKS) and
            lock['data_seed']==data.DATA_SEED==synthetic.SEED and coarse.GRIDS==GRIDS,
            'wrong comparison')
    require(lock['replay_code']==h._code() and
            {'physics_audit.py','coarse.py'}<=set(lock['replay_code']), 'unsealed solver source')
    plan = lock['plan']
    count = plan['count']
    require(type(count) is int and count>0 and count%len(h.REGIMES)==0 and
            lock['regimes']==[synthetic.regime('test',i) for i in range(count)],
            'unexpected regime schedule')
    for values in (plan['arms'],plan['seeds']):
        require(values and len(set(values))==len(values),'incomplete plan')
    require(set(plan['arms'])<=set(runner.ARMS) and
            all(type(s) is int and s>=0 for s in plan['seeds']), 'invalid model key')
    jobs = {f'{t}.{a}.{s}' for t in h.TASKS for a in plan['arms'] for s in plan['seeds']}
    require(set(lock['jobs'])==jobs,'incomplete sealed panel')
    return lock


def _shape(lock):
    return lock['plan']['count'],synthetic.LENGTHS['test'],1


def _keys():
    for task in h.TASKS:
        for n in GRIDS:
            yield task,n,f'{task}.{n}.f64'


def _cost(cost, task, n, shape):
    require(cost['task']==task and cost['n']==n and cost['objects']==shape[0] and
            cost['queries']==shape[1] and cost['backend']=='CPU' and
            cost['threads']==1 and cost['dtype']=='float64' and
            all(finite(cost[k]) for k in ('wall_seconds','cpu_seconds')),
            'inconsistent solver timing')


def predict(seal, sha256, out):
    """Use geometry and physical driver tokens only. No train, val or test fields."""
    out = Path(out)
    require(not out.exists() and not out.is_symlink(), 'choose a fresh forecast directory')
    lock = _lock(Path(seal),sha256)
    shape = _shape(lock)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'forecasts'
        stage.mkdir()
        original = h._raw(Path(seal))
        require(sha(original)==sha256, 'seal changed during copy')
        (stage/'seal.json').write_bytes(original)
        forecasts = {}
        for task in h.TASKS:
            rows = h._inputs(task,shape[0])
            require(h._input_pin(rows)==lock['inputs'][task], 'public input mismatch '+task)
            x,q = (np.stack([r[k] for r in rows]) for k in ('x','q'))
            for n in GRIDS:
                field,cost = coarse.predict(task,x.copy(),q.copy(),n=n)
                require(field.shape==shape and field.dtype==np.float64 and np.isfinite(field).all(),
                        'invalid physical forecast')
                _cost(cost,task,n,shape)
                raw = np.ascontiguousarray(field,dtype='<f8').tobytes()
                name = f'{task}.{n}.f64'
                (stage/name).write_bytes(raw)
                forecasts[name] = dict(sha256=sha(raw), cost=cost)
        require(lock['replay_code']==h._code(), 'solver source changed during prediction')
        manifest = dict(version=1, seal_sha256=sha256, inputs=lock['inputs'],
                        shape=list(shape), units='physical', dtype='<f8', forecasts=forecasts,
                        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
        pin = h._write(stage/'manifest.json',manifest)
        (stage/'manifest.sha256').write_text(pin+'\n',encoding='ascii')
        require(not out.exists() and not out.is_symlink(), 'forecast directory already exists')
        stage.rename(out)
    return pin


def _forecasts(folder, external):
    local = h._raw(folder/'manifest.sha256').decode('ascii').strip()
    require(external is None or external==local,'external prediction digest mismatch')
    manifest,_ = h._json(folder/'manifest.json',local)
    lock = _lock(folder/'seal.json',manifest['seal_sha256'])
    shape = _shape(lock)
    require(manifest['version']==1 and manifest['inputs']==lock['inputs'] and
            manifest['shape']==list(shape) and manifest['dtype']=='<f8' and
            manifest['units']=='physical' and
            set(manifest['forecasts'])=={name for _,_,name in _keys()}, 'forecast plan mismatch')
    arrays = {}
    for task,n,name in _keys():
        info = manifest['forecasts'][name]
        _cost(info['cost'],task,n,shape)
        raw = h._raw(folder/name)
        require(len(raw)==8*np.prod(shape) and sha(raw)==info['sha256'], 'forecast changed '+name)
        value = np.frombuffer(raw,dtype='<f8').reshape(shape)
        require(np.isfinite(value).all(), 'nonfinite forecast '+name)
        arrays[task,n] = value
    return lock,manifest,local,arrays


def _indices(lock, tag):
    return [i for i,r in enumerate(lock['regimes']) if tag=='all' or tag==r]


def _completed(test, lock, seal_sha):
    """Validate every frozen job and slice before regenerating any labels."""
    done,digest = h._json(test/'complete.json')
    require(done['seal_sha256']==seal_sha and done['analysis']==lock['analysis'],
            'holdout completion belongs to a different comparison')
    predictions,_ = h._json(test/'predictions.json',done['predictions_sha256'])
    jobs = lock['jobs']
    require(predictions['seal_sha256']==seal_sha and
            set(predictions['forecasts'])==set(jobs),'incomplete model predictions')
    folders = {tag:('' if tag=='all' else 'regimes/'+tag+'/') for tag in TAGS}
    paths = {prefix+k+'.json' for prefix in folders.values() for k in jobs}
    require(paths==set(done['receipts']), 'missing or unexpected holdout receipts')
    panels,whole = {},{}
    for tag,prefix in folders.items():
        ids = _indices(lock,tag)
        for key,job in jobs.items():
            rel = prefix+key+'.json'
            p = test/rel
            r,_ = h._json(p,done['receipts'][rel])
            task = job['task']
            require(validate(r,p,'test')==(task,job['arm'],job['seed']) and
                    r['checkpoint']=='final' and r['sha256']==job['sha256'] and
                    r['dev_receipt_sha256']==job['receipt_sha256'] and
                    r['prediction_sha256']==predictions['forecasts'][key]['prediction_sha256'],
                    'wrong frozen state '+rel)
            m = r['meta']
            require(panels.setdefault((task,tag),m)==m and m['regime']==tag and
                    m['data_seed']==data.DATA_SEED and m['seal_sha256']==seal_sha and
                    m['train_sha256']==lock['development'][task]['train_sha256'] and
                    m['source_indices']==ids and m['regimes']==[lock['regimes'][i] for i in ids]
                    and m['test_count']==len(ids) and m['sensors']==m['target_observations']==0,
                    'unpaired holdout '+rel)
            if tag=='all':
                require(all(m[k]==v for k,v in lock['inputs'][task].items()), 'different inputs')
                whole[key] = r['errors']
            else:
                require(r['errors']==[whole[key][i] for i in ids],'wrong regime scores '+rel)
    return digest,panels


def _scales(task, lock):
    panel = lock['development'][task]
    train = data._generated(task,'train',data.DATA_SEED,panel['train_count'])
    require(all(panel[k]==v for k,v in data._summary('train',train).items()),
            'training panel changed '+task)
    reference = data._packed(train,data.episodes.scales(train),'cpu')
    mu,sd = (reference[k][0,:1].double().numpy() for k in ('ymean','ystd'))
    require(np.isfinite(mu).all() and np.isfinite(sd).all() and np.all(sd>0),'invalid scales')
    return mu,sd,np.zeros(1),np.ones(1)


def _evaluate(lock, panels, arrays):
    results = []
    for task in h.TASKS:
        stats = _scales(task,lock)
        rows = data._generated(task,'test',data.DATA_SEED,lock['plan']['count'])
        for tag in TAGS:
            subset = [rows[i] for i in _indices(lock,tag)]
            require(all(panels[task,tag][k]==v for k,v in data._summary('test',subset).items()),
                    'holdout labels or input order differ '+task+' '+tag)
        target = data._packed(rows,stats,'cpu')
        mu,sd = stats[:2]
        y,w = (np.stack([r[k] for r in rows]) for k in ('y','w'))
        for n in GRIDS:
            raw = arrays[task,n]
            standardized = torch.zeros_like(target['y'])
            standardized[...,:1] = torch.from_numpy(((raw-mu)/sd).astype('f4'))
            values = np.asarray(runner.score(standardized,target))
            physical = np.asarray(coarse.evaluate(raw,y,w,train_sd=sd)['physical_errors'])
            for tag in TAGS:
                ids = _indices(lock,tag)
                results.append(dict(task=task,n=n,regime=tag,objects=len(ids),
                                    error=float(values[ids].mean()),
                                    physical_rmse=float(physical[ids].mean()),
                                    train_sd=float(sd.item())))
    return results


def score(pred, test, out, sha256=None):
    """Publish one standalone JSON report. Never revise the holdout directory."""
    pred,test,out = Path(pred),Path(test),Path(out)
    require(not out.exists() and not out.is_symlink(),'choose a fresh report path')
    require(all(root.resolve() not in out.resolve().parents for root in (test,pred)),
            'keep the physics report separate')
    lock,manifest,pin,arrays = _forecasts(pred,sha256)
    seal_sha = manifest['seal_sha256']
    complete,panels = _completed(test,lock,seal_sha)
    results = _evaluate(lock,panels,arrays)
    require(sha(h._raw(test/'complete.json'))==complete and lock['replay_code']==h._code(),
            'comparison changed during scoring')
    report = dict(version=1, comparison='known-equation CPU controls', split='synthetic test',
                  assumptions='Known PDE, material encoding, boundary profiles and numerical family',
                  metric='Mean per-object weighted RMSE after common train-only standardization',
                  timing='Full task inference per CPU grid, excluding generation and scoring',
                  seal_sha256=seal_sha, prediction_manifest_sha256=pin,
                  external_prediction_digest_checked=sha256 is not None,
                  test_complete_sha256=complete, forecasts=manifest['forecasts'],
                  test_sha256={t:panels[t,'all']['test_sha256'] for t in h.TASKS},
                  results=results)
    return h._write(out,report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    p = commands.add_parser('predict')
    p.add_argument('--seal',required=True)
    p.add_argument('--sha256',required=True)
    p.add_argument('--out',required=True)
    s = commands.add_parser('score')
    s.add_argument('--pred',required=True)
    s.add_argument('--sha256',help='independently recorded predict digest')
    s.add_argument('--test',required=True)
    s.add_argument('--out',required=True)
    args = vars(parser.parse_args(argv))
    action = predict if args.pop('command')=='predict' else score
    print(action(**args))


if __name__=='__main__':
    main()
