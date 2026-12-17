"""Post-score diagnostics on the frozen HX and LDC public replay.

If the seal predates this file, copy *only this script* outside the frozen
package and set PYTHONPATH to the original scoring sources. The original
replay._open source check is mandatory. Use the same NEXTOP_CENTER_ROOT.
The three SHA-256 arguments bind the public seal, committed prediction
manifest and public/complete.json respectively. No models are loaded.

The report contains aggregate statistics only. Each pair is two adjacent
objects in the original salted order. No ordering uses outcomes. The
between-object differences are descriptive, not controlled interventions.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import torch

from nextop import audit, data, holdout as h, public_replay as replay, runner
from nextop.audit import canonical, require, sha

TASKS = ('HX', 'LDC')
PRIMARY = ('Propagate', 'Continuity')
CONTROLS = ('MeshDual', 'ContinuityPRESS')
DRAWS = 10000
SEED = 607


def _arms(lock, task):
    return lock['arms']+lock['extra'].get(task,[])+lock['experts'][task]


def _forecast(path, info, inputs):
    raw = h._raw(path)
    require(sha(raw)==info['prediction_sha256'], 'changed prediction '+path.name)
    src = io.BytesIO(raw)
    pred = np.load(src,allow_pickle=False)
    require(isinstance(pred,np.ndarray) and src.tell()==len(raw) and
            pred.dtype.kind=='f' and pred.dtype.itemsize in (4,8) and
            pred.shape==(inputs['test_count'],inputs['test_q_range'][1],4) and
            np.isfinite(pred).all(), 'invalid prediction '+path.name)
    return pred


def _verified(seal,sha256,manifest,digest,public,complete_sha256,pred):
    """Verify the entire scored replay before touching any test archive."""
    lock = replay._open(seal,sha256)
    index,_ = h._json(Path(manifest),digest)
    complete,_ = h._json(public/'complete.json',complete_sha256)
    require(lock['version']==1 and index['seal_sha256']==sha256 and
            set(index['tasks'])==set(lock['tasks'])==set(lock['panels']),
            'different or incomplete replay manifest')
    expected = dict(seal_sha256=sha256,manifest_sha256=digest,
                    tasks=lock['tasks'],arms=lock['arms'],seeds=lock['seeds'],
                    extra=lock['extra'],experts=lock['experts'])
    receipts = complete['receipts']
    keys = {f'{t}.{a}.{s}' for t in lock['tasks'] for a in _arms(lock,t)
            for s in lock['seeds']}
    require(complete==dict(expected,receipts=receipts) and
            keys==set(receipts)==set(lock['jobs']) and
            {p.stem for p in public.glob('*.*.*.json')}==keys, 'incomplete score receipts')
    snapshots = {}
    for t in lock['tasks']:
        panel = lock['panels'][t]
        require(panel['task']==t and panel['data_seed']==data.DATA_SEED and
                panel['sensors']==panel['target_observations']==panel['group_overlap']==0,
                'incompatible development panel '+t)
        folder = pred/t
        doc,_ = h._json(folder/'predictions.json',index['tasks'][t])
        records,inputs = doc['records'],doc['inputs']
        task_keys = {key for key in keys if key.startswith(t+'.')}
        require(not folder.is_symlink() and doc['task']==t and doc['seal_sha256']==sha256
                and set(records)==task_keys=={p.stem for p in folder.glob('*.npy')}
                and inputs['test_count']==replay.panel.COUNTS[t], 'forecast set mismatch '+t)
        scores = {}
        common = None
        for key in sorted(task_keys):
            job,info = lock['jobs'][key],records[key]
            p = public/(key+'.json')
            r,_ = h._json(p,receipts[key])
            label = audit.validate(r,p,'test')
            require(label==(job['task'],job['arm'],job['seed']) and
                    set(info)=={'prediction_sha256','inference'} and
                    r['matched_errors'] is None and r['sha256']==job['sha256'] and
                    all(r[k]==v for k,v in {**job['training'],**info}.items()),
                    'score identity, budget or forecast mismatch '+key)
            meta = r['meta']
            if common is None:
                common = meta
            require(meta==common and meta['task']==t and meta['seal_sha256']==sha256 and
                    meta['train_sha256']==panel['train_sha256'] and
                    all(meta[k]==v for k,v in inputs.items()) and
                    sha(''.join(meta['test_'+name+'_sha256'] for name in
                        ('groups','inputs','labels')).encode())==meta['test_sha256'],
                    'unpaired or inconsistent score metadata '+key)
            _forecast(folder/(key+'.npy'),info,inputs)
            scores[key] = r['errors']
        if t in TASKS:
            require(set((*PRIMARY,*CONTROLS,'QPE'))<=set(_arms(lock,t)),
                    'missing prespecified arm '+t)
            snapshots[t] = (doc,common,scores)
    require(set(snapshots)==set(TASKS),'missing shared-grid panels')
    return lock,snapshots


def _aligned(train,rows,t,inputs):
    """The upstream salted ordering and train/validation exclusion are replayed."""
    groups = [r['group'] for r in rows]
    require(len(rows)>=4 and len(rows)%2==0 and len(set(groups))==len(rows)
            and set(groups).isdisjoint(r['group'] for r in train), 'unpaired or overlapping objects')
    require(h._input_pin(rows)==inputs,'changed public inputs or order '+t)
    q,w = rows[0]['q'],rows[0]['w']
    require(len(q)==data.CENTERS[t][1] and np.isfinite(q).all() and
            np.isfinite(w).all() and (w>0).all() and np.all(data._center(q)) and
            all(np.array_equal(r['q'],q) and np.array_equal(r['w'],w) for r in rows),
            'non-shared query grid or weights '+t)


def _mse(field,w):
    """One scalar per object or pair, equal channel weights after standardization."""
    return np.einsum('nqc,nqc,q->n',field,field,w)/field.shape[-1]


def _delta(x):
    return (x[::2]-x[1::2])/np.sqrt(2.)


def _components(pred,y,w):
    # Remove the across-object mean at every node and channel, separately
    # for each seed. Averaging predictions first would create an ensemble.
    err = pred-y
    common = err.mean(0,keepdims=True)
    delta,signal = _delta(err),_delta(y)
    total = float(_mse(err,w).mean())
    bias = float(_mse(common,w)[0])
    deviation = float(_mse(err-common,w).mean())
    require(np.isclose(total,bias+deviation,rtol=1.e-10,atol=1.e-14),'MSE decomposition failed')
    pair_mse = _mse(delta,w)
    signal_mse = float(_mse(signal,w).mean())
    pred_mse = float(_mse(delta+signal,w).mean())
    cross = (pred_mse+signal_mse-float(pair_mse.mean()))/2
    stats = dict(mse=total,common_mse=bias,deviation_mse=deviation,
                 mean_object_rmse=float(np.sqrt(_mse(err,w)).mean()),
                 pair_mse=float(pair_mse.mean()),mean_pair_rmse=float(np.sqrt(pair_mse).mean()),
                 predicted_pair_energy=pred_mse,truth_pair_energy=signal_mse,
                 paired_gain=audit.ratio(cross,signal_mse),
                 paired_cosine=audit.ratio(cross,np.sqrt(signal_mse*pred_mse)))
    channels = dict(mse=np.einsum('nqc,nqc,q->c',err,err,w)/len(err),
                    common_mse=np.einsum('nqc,nqc,q->c',common,common,w),
                    pair_mse=np.einsum('nqc,nqc,q->c',delta,delta,w)/len(delta))
    channels['deviation_mse'] = channels['mse']-channels['common_mse']
    return stats,channels,np.sqrt(pair_mse)


def _average(items):
    return {k:(None if any(item[k] is None for item in items)
               else np.mean([item[k] for item in items],axis=0).tolist()) for k in items[0]}


def _summarize(task,names,values,seeds):
    rows = {}
    for arm in names:
        stats,channels,_ = zip(*(values[arm,s] for s in seeds))
        row = _average(stats)
        row['common_fraction'] = audit.ratio(row['common_mse'],row['mse'])
        relative = audit.ratio(row['pair_mse'],row['truth_pair_energy'])
        row['pair_R2_vs_zero_difference'] = None if relative is None else 1-relative
        row['channels'] = _average(channels)
        row['seed_mean_pair_rmse'] = [v['mean_pair_rmse'] for v in stats]
        rows[arm] = row
    # Resample disjoint pairs as blocks, globally shared across arms, and
    # seeds across the same pairs. Three repeated fits are not extra objects.
    errors = np.array([[values[a,s][2] for s in seeds] for a in names])
    rng = np.random.default_rng(SEED)
    boot = audit.bootstrap(errors,audit._weights(rng,len(seeds),DRAWS),DRAWS,rng)
    comparisons = []
    for a in (*PRIMARY,*CONTROLS):
        order = [a]+[b for b in names if b!=a]
        idx = [names.index(b) for b in order]
        for row in audit.paired(errors[idx],boot[:,idx],order,dict(task=task,primary=a)):
            row['pairs'] = row.pop('objects')
            row['pair_wins'] = row.pop('object_wins')
            comparisons.append(row)
    return rows,comparisons


def _analyze(t,lock,snapshot,root,pred):
    doc,meta,scores = snapshot
    train,query = replay._panel(root,t,lock['panels'][t],True)
    _aligned(train,query,t,doc['inputs'])
    require(all(meta[k]==v for k,v in data._summary('test',query).items()),'changed targets '+t)
    target = data._packed(query,data.episodes.scales(train),'cpu')
    y = target['y'].numpy().astype(float)
    w = target['w'][0].numpy().astype(float)
    c = replay.panel.CHANNELS[t]
    require((target['cm'].numpy()==(np.arange(4)<c)).all(),'unexpected output channels')
    values = {}
    for key,job in replay._keys(lock,t).items():
        pred_y = _forecast(pred/t/(key+'.npy'),doc['records'][key],doc['inputs'])
        check = runner.score(torch.from_numpy(pred_y),target)
        require(np.allclose(check,scores[key],rtol=1.e-10,atol=1.e-12),'score replay failed '+key)
        values[job['arm'],job['seed']] = _components(pred_y[...,:c].astype(float),y[...,:c],w)
    stats,comparisons = _summarize(t,_arms(lock,t),values,lock['seeds'])
    return dict(objects=len(query),pairs=len(query)//2,nodes=len(w),channels=c,
                input_order_sha256=doc['inputs']['test_groups_sha256'],arms=stats),comparisons


def run(*,seal,sha256,manifest,digest,public,complete_sha256,pred,root,out):
    public,pred,out = map(Path,(public,pred,out))
    require(not out.exists() and not out.is_symlink(),'choose a fresh report path')
    require(not public.is_symlink() and not pred.is_symlink(),'linked score directories')
    lock,snapshots = _verified(seal,sha256,manifest,digest,public,complete_sha256,pred)
    # Both panels must pass the public-only geometry and disjointness audit
    # before either of the two test label sets may be loaded.
    for t in TASKS:
        train,query = replay._panel(root,t,lock['panels'][t],False)
        _aligned(train,query,t,snapshots[t][0]['inputs'])
    stats,contrasts = {},[]
    for t in TASKS:
        stats[t],rows = _analyze(t,lock,snapshots[t],root,pred)
        contrasts.extend(rows)
    adjusted = audit.holm(contrasts)
    require(replay._open(seal,sha256)==lock and sha(h._raw(Path(manifest)))==digest and
            sha(h._raw(public/'complete.json'))==complete_sha256,'changed scoring envelope')
    report = dict(version=1,seal_sha256=sha256,manifest_sha256=digest,
                  complete_sha256=complete_sha256,script_sha256=sha(h._raw(Path(__file__))),
                  seeds=lock['seeds'],summary=stats,comparisons=contrasts,
                  scope='Exploratory post-score analysis of two previously used public panels',
                  normalization='Training SD, equal channels, original quadrature, then mean over seeds',
                  decomposition='MSE = squared across-object mean residual + centered residual MSE',
                  pairing='Consecutive disjoint objects in original salted order, delta=(a-b)/sqrt(2)',
                  comparison='Mean per-pair RMSE, difference = control minus primary, positive favors primary',
                  paired_gain='Inner product of predicted and true deltas divided by true delta energy',
                  bootstrap=dict(draws=DRAWS,seed=SEED,blocks='pairs and seeds, shared across arms',
                                 intervals='pointwise percentile 95%',holm_tests=adjusted))
    return h._write(out,report)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('seal','sha256','manifest','digest','public','complete-sha256','pred','root','out'):
        p.add_argument('--'+flag,required=True)
    print(run(**vars(p.parse_args(argv))))


if __name__=='__main__':
    main()
