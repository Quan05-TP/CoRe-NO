"""Freeze a comparison, then score the two synthetic holdouts exactly as frozen.

    python -B -m nextop.holdout seal --runs RUN1 RUN2 --sources SRC1 SRC2 \
        --arms Response Base Kernel FNO --seeds 13 29 47 --count 256 --out lock.json
    python -B -m nextop.holdout score --seal lock.json --sha256 SAVED_DIGEST --out results

SRCi is the original nextop package directory or its parent. Shared atlas and
zero423 modules are resolved from the scoring interpreter's PYTHONPATH. Record
the printed digest independently before scoring. A digest checks integrity,
it cannot establish who approved a plan or prevent another process resealing.

Only final states are saved by queue. No matched-step scores are imputed.
Use nextop.audit --split test on results and on results/regimes/<regime>.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np
import scipy
import torch

from . import audit, data, runner, synthetic
from .audit import canonical, require, sha


HERE = Path(__file__).resolve().parent
TASKS = ('Coated', 'Pulse')
REGIMES = ('id', 'geometry', 'frequency', 'joint')
CORE = ('data.py', 'synthetic.py', 'runner.py', 'response.py', 'kernel.py', 'queue.py')
SHARED = ('atlas.train', 'atlas.episodes', 'atlas.baseline_operators', 'zero423.baselines')
BATCH = 8
_UNPINNED = object()


def _raw(p):
    require(p.is_file() and not p.is_symlink(), 'missing or linked file '+str(p))
    return p.read_bytes()


def _json(p, expected=_UNPINNED):
    raw = _raw(p)
    digest = sha(raw)
    require(expected is _UNPINNED or expected == digest, 'digest mismatch '+str(p))
    obj = json.loads(raw, object_pairs_hook=audit.unique)
    canonical(obj)  # also reject NaN and infinity
    return obj, digest


def _write(path, obj):
    body = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write(body)
    return sha(body)


def _distinct(items, kind):
    require(items and len(set(items)) == len(items), 'empty or duplicate '+kind)


def _package(path):
    root = Path(path).resolve(strict=True)
    return (root/'nextop').resolve() if (root/'nextop').is_dir() else root


def _code():
    # Include the scoring and reporting implementations, even when a historical
    # queue did not know about them. Do not import a historical Linux worker.
    pins = {p.name: sha(_raw(p)) for p in HERE.glob('*.py')
            if not p.name.startswith('test_')}
    for path in (HERE.parent/'fieldcv').glob('*.py'):
        if path.name in {x+'.py' for x in ('__init__','geometry_response','shared_center',
                       'continuation','hxldc_operator','patches','external','kernel')}:
            pins['fieldcv/'+path.name] = sha(_raw(path))
    for key in (*SHARED, 'atlas.baselines', 'atlas.baseline_experts', 'atlas.qpe'):
        pins[key] = sha(_raw(Path(sys.modules[key].__file__).resolve()))
    return pins


def _verify_source(policy, source, current):
    code = policy['code']
    require(set((*CORE, *SHARED)) <= set(code), 'incomplete queue code fingerprints')
    for name, digest in policy.get('priors', {}).items():
        require(Path(name).name==name and name.endswith('.py') and
                current.get('fieldcv/'+name)==digest and
                sha(_raw(source.parent/'fieldcv'/name))==digest,
                'wrong prior source '+name)
    for name, digest in code.items():
        require(name in current, 'missing scoring source '+name)
        old = sha(_raw(source/name)) if name.endswith('.py') else current[name]
        require(digest == old, 'wrong training source '+str(source)+' '+name)
        require(name in ('runner.py', 'queue.py') or old == current[name],
                'incompatible replay source '+name)
    return sorted(name for name in code if code[name] != current[name])


def _inputs(task, count):
    """Build public rows before a field exists. The packer needs a shape stub."""
    rows = []
    for i in range(count):
        item = synthetic.inputs(task, 'test', data.DATA_SEED, i)
        require('y' not in item and not item['sx'].size and not item['sy'].size,
                'nonpublic information in holdout inputs')
        require(len(item['q']) == synthetic.LENGTHS['test'], 'wrong holdout grid')
        y = np.zeros((len(item['q']), 1), dtype='f4')
        rows.append(data._row(dict(item, y=y), full=True))
    require(len({r['group'] for r in rows}) == count, 'repeated holdout group')
    return rows


def _input_pin(rows):
    s = data._summary('test', rows)
    return {k:v for k,v in s.items() if k not in ('test_labels_sha256', 'test_sha256')}


def _panel(panel, policy, task):
    fields = dict(task=task, data_seed=data.DATA_SEED, validation='synthetic',
                  sensors=0, target_observations=0, channels=1, group_overlap=0,
                  train_count=policy['train_count'], val_count=policy['val_count'])
    require(all(panel.get(k) == v for k,v in fields.items()), 'bad development panel '+task)
    for part in ('train', 'val'):
        require(type(panel[part+'_count']) is int and panel[part+'_count'] > 0 and
                panel[part+'_q_range'] == [synthetic.LENGTHS[part]]*2, 'bad panel geometry')
        keys = ('groups_sha256', 'inputs_sha256', 'labels_sha256')
        values = [panel[part+'_'+name] for name in keys]
        require(all(len(v)==64 and all(c in '0123456789abcdef' for c in v) for v in values)
                and sha(''.join(values).encode()) == panel[part+'_sha256'], 'panel digest')


def _job(root, key, policy, receipt_digest, panel):
    p = root/(key+'.json')
    r, _ = _json(p, receipt_digest)
    task, arm, seed = audit.validate(r, p, 'val')
    require(canonical(panel) == canonical(r['meta']), 'development metadata mismatch '+key)
    require(r['cap'] == policy['seconds'] and r['batch'] == policy['batch']
            and r['matched_steps'] == policy['matched'], 'receipt budget mismatch '+key)
    require(r['state_elements'] > 0, 'empty model '+key)
    if arm in audit.STATIC:
        require(r['params'] == r['steps'] == 0, 'invalid analytic fit '+key)
    elif r['params'] > 0:
        require(r['steps'] > 0, 'untrained model '+key)
    digest = sha(_raw(root/'weights'/(key+'.pt')))
    require(r.get('sha256') == digest, 'unverified weights '+key)
    fields = ('params','steps','seconds','setup','cap','batch','state_elements','peak_bytes')
    return dict(task=task, arm=arm, seed=seed, run=str(root), sha256=digest,
                receipt_sha256=receipt_digest, training={k:r[k] for k in fields})


def _snapshot(runs, arms, seeds, count, sources=None, primary=None):
    """No PDE calls. Check complete queues, then bind each selected fit once."""
    runs = [str(Path(r).resolve(strict=True)) for r in runs]
    arms, seeds = list(arms), list(seeds)
    for labels, kind in ((runs,'runs'), (arms,'arms'), (seeds,'seeds')):
        _distinct(labels, kind)
    primary = arms[0] if primary is None else primary
    require(len(arms) >= 2 and primary in arms and set(arms) <= set(runner.ARMS),
            'invalid comparison')
    require(all(type(s) is int and 0 <= s < 2**32 for s in seeds), 'invalid seeds')
    require(type(count) is int and count > 0 and count % len(REGIMES) == 0,
            'count must span a whole number of regime cycles')
    require(TASKS == data.SYNTHETIC == synthetic.TASKS and REGIMES == synthetic.REGIMES
            and data.DATA_SEED == synthetic.SEED, 'synthetic specification changed')
    sources = [str(_package(p)) for p in (sources if sources is not None else [HERE]*len(runs))]
    require(len(sources)==len(runs), 'one source required per run')
    current = _code()
    jobs, panels, queues, budget = {}, {}, {}, {}
    for path, src in zip(runs, sources):
        root = Path(path)
        complete, cd = _json(root/'complete.json')
        policy, pd = _json(root/'policy.json', complete['policy'])
        delta = _verify_source(policy, Path(src), current)
        for k in ('arms','tasks','seeds'):
            _distinct(policy[k], 'policy '+k)
        require(policy['split'] == 'val' and policy['data_seed'] == data.DATA_SEED
                and set(TASKS) <= set(policy['tasks']) and set(seeds) <= set(policy['seeds']),
                'incomplete or incompatible development plan')
        require(all(type(s) is int and s >= 0 for s in policy['seeds']) and
                set(policy['tasks']) <= set(data.TASKS) and
                set(policy['arms']) <= set(runner.ARMS), 'unknown queue labels')
        chosen = [a for a in arms if a in policy['arms']]
        require(chosen, 'unused queue '+path)
        for k in ('batch','matched','seconds','max_steps'):
            require(budget.setdefault(k,policy[k]) == policy[k], 'mixed budgets '+k)
        official = complete['receipts']
        expected = {f'{t}.{a}.{s}' for t in policy['tasks']
                    for a in policy['arms'] for s in policy['seeds']}
        require(set(official) == expected, 'incomplete development queue '+path)
        for key, digest in official.items():
            require(sha(_raw(root/(key+'.json'))) == digest, 'development receipt changed '+key)
        panel_sha = {}
        for task in TASKS:
            panel, panel_sha[task] = _json(root/'panel'/(task+'.json'))
            _panel(panel, policy, task)
            require(canonical(panels.setdefault(task,panel)) == canonical(panel),
                    'unpaired development data '+task)
            for arm in chosen:
                for seed in seeds:
                    key = f'{task}.{arm}.{seed}'
                    require(key not in jobs, 'ambiguous source for '+key)
                    jobs[key] = _job(root,key,policy,official[key],panel)
        queues[path] = dict(source=src, policy=policy, policy_sha256=pd, complete_sha256=cd,
                            panel_sha256=panel_sha, replay_source_changes=delta)
    require(len(jobs) == len(TASKS)*len(arms)*len(seeds), 'unassigned arm')
    plan = dict(runs=runs, sources=sources, arms=arms, seeds=seeds, count=count, primary=primary)
    return dict(version=1, plan=plan, tasks=list(TASKS), data_seed=data.DATA_SEED,
                regimes=[synthetic.regime('test',i) for i in range(count)],
                inputs={t:_input_pin(_inputs(t,count)) for t in TASKS},
                development=panels, queues=queues, jobs=jobs, replay_code=current,
                inference_batch=BATCH, checkpoint='final',
                analysis=dict(split='test', tasks=list(TASKS), primary=primary,
                              controls=[a for a in arms if a!=primary], seeds=seeds,
                              draws=10000, seed=607))


def seal(runs, arms, out, seeds=(13,29,47), count=256, sources=None, primary=None):
    return _write(Path(out), _snapshot(runs, arms, seeds, count, sources, primary))


def _restore(key, job, train):
    # Deserialize the bytes actually checked, including non-parameter buffers.
    raw = _raw(Path(job['run'])/'weights'/(key+'.pt'))
    require(sha(raw) == job['sha256'], 'weights changed after verification '+key)
    state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    runner.seed_all(job['seed'])
    model = runner.Fit(train, job['arm']).to(train['x'].device)
    expected = model.state_dict()
    require(isinstance(state, dict) and state and state.keys() == expected.keys(),
            'incomplete model state '+key)
    for name, value in state.items():
        other = expected[name]
        require(torch.is_tensor(value) and value.shape == other.shape and
                value.dtype == other.dtype and bool(torch.isfinite(value).all()),
                'invalid tensor '+key+' '+name)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(params == job['training']['params'] and
            sum(v.numel() for v in state.values()) == job['training']['state_elements'],
            'model size mismatch '+key)
    model.load_state_dict(state, strict=True)
    return model.eval()


def _prediction_sha(y):
    a = y.contiguous().numpy()
    return sha(str((a.shape,a.dtype.str)).encode()+a.tobytes())


@torch.no_grad()
def _predict_all(lock, device):
    """Return CPU forecasts and train-only scales. No holdout solves here."""
    stats, predictions, measures = {}, {}, {}
    for task in TASKS:
        panel = lock['development'][task]
        train = data._generated(task, 'train', data.DATA_SEED, panel['train_count'])
        require(all(panel[k]==v for k,v in data._summary('train', train).items()),
                'training data differ from official fit '+task)
        public = _inputs(task, lock['plan']['count'])
        require(_input_pin(public)==lock['inputs'][task], 'holdout inputs changed '+task)
        require({r['group'] for r in public}.isdisjoint(r['group'] for r in train),
                'overlapping training and holdout objects')
        reference = data._packed(train, data.episodes.scales(train), device)
        # Exactly the normalization of data.get_synthetic_test. Its public
        # means and deviations have already passed through the float32 packer.
        mu, sd = (reference[k][0,:1].detach().cpu().double().numpy()
                  for k in ('ymean','ystd'))
        require(np.isfinite(mu).all() and np.isfinite(sd).all() and np.all(sd>0),
                'invalid training scales '+task)
        stats[task] = (mu, sd, np.zeros(1), np.ones(1))
        batch = runner.visible(data._packed(public, stats[task], device))
        for key, job in lock['jobs'].items():
            if job['task'] != task:
                continue
            # One model cannot alter the next one's training or query tensors.
            model = _restore(key, job, {k:t.clone() for k,t in reference.items()})
            query = {k:t.clone() for k,t in batch.items()}
            runner.sync(query['x'])
            start = time.perf_counter()
            pred = runner.predict(model, query, batch=BATCH)
            runner.sync(query['x'])
            elapsed = time.perf_counter()-start
            require(pred.shape == (*batch['q'].shape[:2],4) and torch.isfinite(pred).all(),
                    'invalid forecast '+key)
            predictions[key] = pred.detach().cpu().clone()
            measures[key] = dict(inference=elapsed, prediction_sha256=_prediction_sha(predictions[key]))
            del model, pred, query
    require(predictions.keys()==lock['jobs'].keys(), 'missing prediction')
    return predictions, measures, stats


def _reports(stage, lock, seal_sha, predictions, measures, stats):
    """The only holdout label access, after all forecasts have been committed."""
    reports = {}
    for task in TASKS:
        rows = data._generated(task, 'test', data.DATA_SEED, lock['plan']['count'])
        require(_input_pin(rows)==lock['inputs'][task], 'scoring input changed '+task)
        target = data._packed(rows, stats[task], 'cpu')
        scores = {}
        for key, job in lock['jobs'].items():
            if job['task']==task:
                require(_prediction_sha(predictions[key]) == measures[key]['prediction_sha256'],
                        'prediction changed '+key)
                scores[key] = runner.score(predictions[key], target)
        for tag in ('all', *REGIMES):
            folder = stage if tag=='all' else stage/'regimes'/tag
            indices = [i for i,r in enumerate(lock['regimes']) if tag=='all' or tag==r]
            meta = dict(task=task, data_seed=data.DATA_SEED, sensors=0, target_observations=0,
                        seal_sha256=seal_sha, regime=tag, source_indices=indices,
                        regimes=[lock['regimes'][i] for i in indices],
                        train_sha256=lock['development'][task]['train_sha256'],
                        test_labels='synthetic holdout scoring only',
                        **data._summary('test', [rows[i] for i in indices]))
            for key, errors in scores.items():
                job = lock['jobs'][key]
                r = dict(task=task, arm=job['arm'], seed=job['seed'], meta=meta,
                         errors=[errors[i] for i in indices], checkpoint='final',
                         matched_errors=None, matched_steps=None, matched_seconds=None,
                         sha256=job['sha256'], dev_receipt_sha256=job['receipt_sha256'],
                         inference_scope='entire task, all regimes', **job['training'], **measures[key])
                p = folder/(key+'.json')
                reports[p.relative_to(stage).as_posix()] = _write(p,r)
    args = {k:v for k,v in lock['analysis'].items() if k not in ('draws','seed')}
    for folder in (stage, *(stage/'regimes'/tag for tag in REGIMES)):
        audit.read_panel(folder, **args)
    return reports


def _runtime(device):
    gpu = torch.cuda.get_device_name(device) if device.type=='cuda' else None
    return dict(device=str(device), gpu=gpu, python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, torch=str(torch.__version__),
                cuda=torch.version.cuda, float32_matmul=torch.get_float32_matmul_precision(),
                cudnn_tf32=torch.backends.cudnn.allow_tf32,
                cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                scoring='CPU float64 weighted RMSE on standardized fields')


def score(seal, sha256, out, device='cuda'):
    require(isinstance(sha256,str) and len(sha256)==64, 'external seal digest required')
    out = Path(out)
    require(not out.exists() and not out.is_symlink(), 'choose a fresh output directory')
    lock, _ = _json(Path(seal), sha256)
    require(canonical(lock) == canonical(_snapshot(**lock['plan'])), 'seal no longer matches')
    device = torch.device(device)
    require(device.type in ('cuda','cpu'), 'unknown replay device')
    runtime = _runtime(device)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'results'
        stage.mkdir()
        predictions, measures, stats = _predict_all(lock,device)
        commit = _write(stage/'predictions.json', dict(seal_sha256=sha256, forecasts=measures))
        require(sha(_raw(Path(seal))) == sha256 and _code()==lock['replay_code'],
                'seal or source changed during replay')
        reports = _reports(stage,lock,sha256,predictions,measures,stats)
        _write(stage/'complete.json', dict(seal_sha256=sha256, runtime=runtime,
                                           predictions_sha256=commit, receipts=reports,
                                           analysis=lock['analysis']))
        require(not out.exists(), 'output directory already exists')
        stage.rename(out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    s = sub.add_parser('seal')
    s.add_argument('--runs', nargs='+', required=True)
    s.add_argument('--sources', nargs='+', help='original nextop sources in queue order')
    s.add_argument('--arms', nargs='+', choices=runner.ARMS, required=True)
    s.add_argument('--primary', help='default is the first specified arm')
    s.add_argument('--seeds', nargs='+', type=int, default=[13,29,47])
    s.add_argument('--count', type=int, default=256)
    s.add_argument('--out', type=Path, required=True)
    t = sub.add_parser('score')
    t.add_argument('--seal', type=Path, required=True)
    t.add_argument('--sha256', required=True)
    t.add_argument('--device', default='cuda')
    t.add_argument('--out', type=Path, required=True)
    args = vars(p.parse_args(argv))
    run = seal if args.pop('action') == 'seal' else score
    print(run(**args))


if __name__=='__main__':
    main()
