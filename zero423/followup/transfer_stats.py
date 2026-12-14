"""Retrospective, paired AirfRANS core comparison on the original 423 splits.

python -B research423/zero423/followup/transfer_stats.py outputs/MCP129-results423.zip outputs/transfer1215-results.zip --out outputs/transfer1215.csv

GF supplies only channel four of every hybrid. Deterministic panel fields
are identical across seeds. Average standardized squared errors over fixed
seeds, channels and held-out groups before taking a square root. Positive
gain means smaller error. Intervals resample groups within each task, paired
across all methods and seeds. They are pointwise, conditional on the fits.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


TASKS = ('AR', 'AA', 'AG')
SEEDS = (13, 29, 47)
BASE = ('GF', 'P', 'S')
PANELS = ('Pressure', 'Shifted', 'Kutta', 'Lift')
METRICS = ('all4', 'uvp', 'u', 'v', 'p', 'nu_t')
ORIGINAL = 'd13c71aa9d3aa4984c966b7f7a4c4a667bdb84d41874cc727c272dddb3aa780f'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), 'duplicate JSON key')
    return out


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


def member(z, path):
    require(z.namelist().count(path) == 1, 'missing or duplicate member '+path)
    return z.read(path)


def _array(score, groups, channels, label):
    by = score['mse_by_group']
    require(sorted(by) == groups and score['groups'] == len(groups) >= 2,
            'unpaired groups: '+label)
    mse = np.asarray([by[g] for g in groups], dtype=float)
    phys = np.asarray(score['physical_rmse'], dtype=float)
    require(mse.shape == (len(groups), channels) and phys.shape == (channels,)
            and np.isfinite(mse).all() and np.isfinite(phys).all()
            and (mse >= 0).all() and (phys >= 0).all()
            and np.isclose(score['error'], np.sqrt(mse.mean()), rtol=1.e-6, atol=1.e-12),
            'invalid score: '+label)
    return mse, phys


def _reference(z, run, receipt):
    # The compact export kept only channel averages and a hash of the original
    # file. Require that exact file for the per-channel and hybrid comparisons.
    raw = member(z, f'runs/{run}/scores.json')
    require(sha(raw) == receipt['score_sha256'], 'old score hash mismatch: '+run)
    item = decode(raw)
    require(item['run'] == run and item['checkpoint_sha256'] == receipt['checkpoint_sha256'],
            'wrong run or checkpoint: '+run)
    return item['views']['test']['core']


def _task(z, doc, task, receipts, metrics):
    panel = doc['tasks'][task]
    groups = sorted(panel['Pressure']['mse_by_group'])
    original, physical = {}, []
    for method in BASE:
        rows = []
        for seed in SEEDS:
            name = f'{task}-{method}-{seed}'
            receipt = receipts[name]
            ref = _reference(z, name, receipt)
            mse, phys = _array(ref, groups, 4, name)
            test = receipt['views']['test']
            # export423 averaged channels in sorted group-ID order.
            require(test['physical_factor'] == 1 and len(test['group_mse']) == len(groups)
                    and np.allclose(test['group_mse'], mse.mean(1), rtol=1.e-10, atol=1.e-13),
                    '423 group receipt mismatch: '+name)
            row = metrics[name]
            require(int(row['groups']) == len(groups)
                    and np.isclose(float(row['primary_nrmse']), ref['error'], rtol=1.e-10)
                    and np.allclose(decode(row['primary_physical_rmse']), phys,
                                    rtol=1.e-10, atol=0.), '423 physical receipt mismatch: '+name)
            rows.append(mse)
            physical.append(phys)
        original[method] = np.stack(rows)
    # Infer the training output SD independently for each task. Every old
    # checkpoint and every new field must use the same conversion per channel.
    energies = np.concatenate(list(original.values())).mean(1)
    physical = np.asarray(physical)
    require((energies.sum(0) > 0).all(), 'unidentified physical scale: '+task)
    scale = np.sqrt((physical**2).sum(0)/energies.sum(0))
    require((scale > 0).all() and np.isfinite(scale).all()
            and np.allclose(np.sqrt(energies)*scale, physical, rtol=2.e-6, atol=0.),
            'inconsistent original physical scale: '+task)
    hybrid = {}
    turbulence = original['GF'][..., 3:]
    for method in PANELS:
        mse, phys = _array(panel[method], groups, 3, task+'-'+method)
        require(np.allclose(np.sqrt(mse.mean(0))*scale[:3], phys, rtol=2.e-6, atol=0.),
                'new physical scale mismatch: '+task+'-'+method)
        uvp = np.broadcast_to(mse, (len(SEEDS), *mse.shape))
        hybrid[method+'+GF'] = np.concatenate((uvp, turbulence), axis=-1)
    return {**original, **hybrid}, scale


def _bootstrap(group_mse, draws, rng):
    # Fixed seed blocks are already pooled. The first axis is the sole
    # resampling unit, with one shared draw for every method and channel set.
    n = len(group_mse)
    matrix = np.ascontiguousarray(group_mse.reshape(n, -1))
    result = np.empty((draws, matrix.shape[1]))
    for start in range(0, draws, 512):
        k = min(512, draws-start)
        ids = rng.integers(n, size=(k, n)) + n*np.arange(k)[:, None]
        counts = np.bincount(ids.ravel(), minlength=k*n).reshape(k, n)
        result[start:start+k] = np.sqrt((counts/n) @ matrix)
    return result.reshape(draws, *group_mse.shape[1:])


def _gain(a, b):
    return 100*(1-a/b) if b > 0 else None


def _rows(task, values, scale, draws, seed):
    names = list(values)
    losses = np.stack(list(values.values()))  # method, seed, group, channel
    losses = np.concatenate((losses.mean(-1, keepdims=True),
                             losses[..., :3].mean(-1, keepdims=True), losses), -1)
    per_seed = np.sqrt(losses.mean(2))
    groups = np.moveaxis(losses.mean(1), 1, 0)
    pooled = np.sqrt(groups.mean(0))
    boot = _bootstrap(groups, draws, np.random.default_rng([seed, TASKS.index(task)]))
    i = names.index('Pressure+GF')
    for j, ref in enumerate(names):
        if j == i:
            continue
        for c, metric in enumerate(METRICS):
            a, b = pooled[i, c], pooled[j, c]
            x, y = boot[:, i, c], boot[:, j, c]
            lo, hi = np.percentile(x-y, [2.5, 97.5])
            gl, gh = (np.percentile(100*(1-x/y), [2.5, 97.5])
                      if (y > 0).all() else (None, None))
            unit = scale[c-2] if c >= 2 else None
            row = dict(task=task, groups=len(groups), metric=metric, candidate=names[i],
                       reference=ref, candidate_rmse=a, reference_rmse=b, delta_rmse=a-b,
                       delta_lo=lo, delta_hi=hi, gain_pct=_gain(a, b), gain_lo=gl, gain_hi=gh,
                       physical_sd=unit, candidate_physical_rmse=a*unit if c >= 2 else None,
                       reference_physical_rmse=b*unit if c >= 2 else None,
                       group_wins=int((groups[:, i, c] < groups[:, j, c]).sum()),
                       draws=draws, bootstrap_seed=seed, interval='paired group percentile 95%')
            for n, s in enumerate(SEEDS):
                row[f'gain_{s}_pct'] = _gain(per_seed[i, n, c], per_seed[j, n, c])
            yield row


def analyze(old, new, draws=10000, seed=20261215):
    """Read two ZIP byte strings, verify matched scores, return anonymized rows."""
    require(draws >= 2 and seed >= 0, 'invalid bootstrap options')
    with zipfile.ZipFile(io.BytesIO(old)) as z:
        manifest = sha(member(z, 'manifest.json'))
        receipts = decode(member(z, 'score_receipts.json'))
        metrics = {}
        for r in csv.DictReader(io.StringIO(member(z, 'metrics.csv').decode('utf-8-sig'))):
            if r['view'] == 'test':
                key = '-'.join(r[k] for k in ('task', 'method', 'seed'))
                require(key not in metrics, 'duplicate 423 metric')
                metrics[key] = r
    rows = []
    with zipfile.ZipFile(io.BytesIO(new)) as z:
        doc = decode(member(z, 'result.json'))
        require(doc['manifest_sha256'] == manifest, '423 manifest mismatch')
        for task in TASKS:
            values, scale = _task(z, doc, task, receipts, metrics)
            rows.extend(_rows(task, values, scale, draws, seed))
    return rows


def self_test():
    """Exercise paired ZIP verification and direct group resampling in memory."""
    def pack(files):
        out = io.BytesIO()
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
            for name, raw in files.items():
                z.writestr(name, raw)
        return out.getvalue()

    def encode(obj):
        return json.dumps(obj).encode()

    def score(mse):
        by = {str(i): mse[i].tolist() for i in rng.permutation(len(mse))}
        return dict(groups=len(mse), mse_by_group=by, error=float(np.sqrt(mse.mean())),
                    physical_rmse=(np.sqrt(mse.mean(0))*scale[:mse.shape[1]]).tolist())

    rng = np.random.default_rng(671)
    old, new, receipts = {'manifest.json': b'{}'}, {}, {}
    doc = dict(manifest_sha256=sha(old['manifest.json']), tasks={})
    text = io.StringIO()
    csvout = csv.writer(text)
    csvout.writerow('task method seed view primary_nrmse groups primary_physical_rmse'.split())
    scale = np.array([3., 4., 2000., .01])
    gf = []
    for t, task in enumerate(TASKS):
        n = 6+t
        for method in BASE:
            for i, seed in enumerate(SEEDS):
                run = f'{task}-{method}-{seed}'
                mse = rng.lognormal(size=(n, 4))*(i+1)**3
                if task == 'AR' and method == 'GF':
                    gf.append(mse)
                core = score(mse)
                raw = encode(dict(run=run, checkpoint_sha256=sha(run.encode()),
                                  views=dict(test=dict(core=core))))
                new[f'runs/{run}/scores.json'] = raw
                test = dict(physical_factor=1., group_mse=mse.mean(1).tolist())
                receipts[run] = dict(checkpoint_sha256=sha(run.encode()),
                                     score_sha256=sha(raw), views=dict(test=test))
                csvout.writerow([task, method, seed, 'test', core['error'], n,
                                 json.dumps(core['physical_rmse'])])
        values = {m:rng.lognormal(size=(n, 3)) for m in PANELS}
        doc['tasks'][task] = {k:score(v) for k,v in values.items()}
        if task == 'AR':
            uvp = values['Pressure']
    old.update({'metrics.csv':text.getvalue().encode(), 'score_receipts.json':encode(receipts)})
    new['result.json'] = encode(doc)
    archive = pack(old)
    rows = analyze(archive, pack(new), draws=637, seed=381)
    require(len(rows) == 108, 'comparison count')
    ar = {r['metric']: r for r in rows if r['task']=='AR' and r['reference']=='GF'}
    np.testing.assert_allclose(ar['nu_t']['gain_pct'], 0.)
    np.testing.assert_allclose(ar['uvp']['candidate_rmse'], np.sqrt(uvp.mean()))
    gf = np.stack(gf)
    a = (uvp.sum(1)[None]+gf[:, :, 3])/4
    b = gf.mean(-1)
    check = ar['all4']
    np.testing.assert_allclose(check['candidate_rmse'], np.sqrt(a.mean()))
    np.testing.assert_allclose(check['gain_pct'], 100*(1-np.sqrt(a.mean()/b.mean())))
    ids = np.random.default_rng([381, 0]).integers(6, size=(637, 6))
    paired = 100*(1-np.sqrt(a[:, ids].mean((0, 2))/b[:, ids].mean((0, 2))))
    np.testing.assert_allclose([check['gain_lo'], check['gain_hi']], np.percentile(paired, [2.5, 97.5]))
    for i, seed in enumerate(SEEDS):
        np.testing.assert_allclose(check[f'gain_{seed}_pct'], 100*(1-np.sqrt(a[i].mean()/b[i].mean())))
    for problem in ('manifest', 'group', 'physical', 'hash'):
        bad = decode(new['result.json'])
        m = bad['tasks']['AR']['Pressure']
        files = new.copy()
        if problem == 'manifest':
            bad['manifest_sha256'] = 'wrong'
        if problem == 'group':
            m['mse_by_group']['other'] = m['mse_by_group'].pop('0')
        if problem == 'physical':
            m['physical_rmse'][2] *= 100.
        if problem == 'hash':
            files['runs/AR-GF-13/scores.json'] += b' '
        files['result.json'] = encode(bad)
        try:
            analyze(archive, pack(files), draws=5)
        except ValueError as error:
            require(problem in str(error), 'unexpected validation failure')
        else:
            raise AssertionError('failed to reject '+problem)
    print('OK: synthetic archives, pooled and seed metrics, paired intervals, rejection checks')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original', type=Path, nargs='?')
    p.add_argument('transfer', type=Path, nargs='?')
    p.add_argument('--out', type=Path)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--old-sha256', default=ORIGINAL)
    p.add_argument('--sha256')
    p.add_argument('--draws', type=int, default=10000)
    p.add_argument('--seed', type=int, default=20261215)
    args = p.parse_args(argv)
    if args.self_test:
        return self_test()
    if not (args.original and args.transfer and args.out):
        p.error('provide both archives and --out path.csv')
    require(args.out.resolve() not in (args.original.resolve(), args.transfer.resolve()),
            'output must be separate')
    old, new = args.original.read_bytes(), args.transfer.read_bytes()
    pins = dict(original_sha256=sha(old), transfer_sha256=sha(new))
    require(pins['original_sha256'] == args.old_sha256.lower(), 'original ZIP hash mismatch')
    require(not args.sha256 or pins['transfer_sha256'] == args.sha256.lower(),
            'transfer ZIP hash mismatch')
    rows = analyze(old, new, args.draws, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf8', newline='') as f:
        table = csv.DictWriter(f, fieldnames=[*rows[0], *pins])
        table.writeheader()
        table.writerows(dict(r, **pins) for r in rows)
    print(len(rows), 'paired comparisons ->', args.out)


if __name__ == '__main__':
    main()
