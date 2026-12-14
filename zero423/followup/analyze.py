"""Recompute paired group estimates from a complete 96-fit follow-up result.

From the repository root:
    python -m zero423.followup.analyze result.json --out analysis96 --draws 10000

The runner's results.zip can be used directly instead of result.json.
The independent sampling units are held-out groups. Seeds are fixed blocks.
No fitting, model selection, checkpoint access or GPU is needed here.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


SEEDS = (71, 89, 107)
BASE = ('P', 'S', 'I', 'PM', 'DK', 'NP', 'B')
METHODS = {'LDC': BASE + ('G', 'C', 'Spatial', 'IDW'),
           'HX': BASE + ('G', 'C', 'Spatial', 'IDW'),
           'AR': BASE + ('GF', 'T', 'Innovation')}
SOURCE_CHANNELS = {'LDC': ('0', '1', '2'), 'HX': ('1', '3', '4', '5'),
                   'AR': ('u', 'v', 'p', 'nu_t')}
EXTRA = {'P': ('noSourcePrivate', 'noTargetPrivate', 'neither'),
         'Innovation': ('anchor', 'raw', 'permuted', 'noReadings')}


def views(method):
    return ('main',) + EXTRA.get(method, ())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        _require(key not in obj, 'duplicate key: ' + key)
        obj[key] = value
    return obj


def _check_keys(obj, expected, label):
    _require(isinstance(obj, dict), label + ' must be an object')
    missing, extra = set(expected) - obj.keys(), obj.keys() - set(expected)
    _require(not missing and not extra,
             f'{label}: missing {sorted(missing)}, unexpected {sorted(extra)}')


def _read(raw):
    """Verify the runner's freeze chain when the complete archive is available."""
    if not zipfile.is_zipfile(io.BytesIO(raw)):
        return json.loads(raw, object_pairs_hook=_unique)
    names = ('result', 'design', 'inputs', 'freeze', 'full')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in names:
            _require(z.namelist().count(name+'.json') == 1, f'missing or duplicate {name}.json')
        members = {name: z.read(name+'.json') for name in names}
    docs = {key: json.loads(value, object_pairs_hook=_unique) for key, value in members.items()}
    result, design, inputs, freeze, full = (docs[key] for key in names)
    for name, owner in (('design', freeze), ('inputs', freeze), ('freeze', result)):
        _require(hashlib.sha256(members[name]).hexdigest() == owner.get(name), name+' hash mismatch')
    _require(result.get('design') == design and result.get('fits') == freeze.get('fits')
             and result.get('data') == full, 'inconsistent frozen archive')
    for task in METHODS:
        test = dict(full[task]['test'])
        _require(bool(test.pop('sha256', None)) and dict(full[task], test=test) == inputs.get(task),
                 'changed pre-score data: ' + task)
    for seed in SEEDS:
        run = f'AR-Innovation-{seed}'
        score = result['scores'][run]
        _require(score['noReadings'] == score['anchor'], 'failed fallback: ' + run)
    return result


def _tensor(doc, task, entries):
    """Align on explicit group IDs. Shape [method-view, seed, group, channel]."""
    groups = None
    data = []
    for method, view in entries:
        block = []
        for seed in SEEDS:
            run = f'{task}-{method}-{seed}'
            fit = doc['fits'][run]
            _require(isinstance(fit, dict) and fit.get('seed', seed) == seed
                     and fit.get('run', run) == run, f'fit identity mismatch: {run}')
            scores = doc['scores'][run]
            _check_keys(scores, views(method), run)
            label = f'{run}/{view}'
            score = scores[view]
            _require(isinstance(score, dict) and isinstance(score.get('mse_by_group'), dict),
                     f'missing group MSE: {label}')
            by = score['mse_by_group']
            if groups is None:
                groups = sorted(by)
                _require(len(groups) >= 2, f'need at least two groups: {task}')
            _require(len(groups) == score.get('groups') and sorted(by) == groups,
                     f'mismatched paired groups: {label}')
            arr = np.asarray([by[g] for g in groups])
            _require(arr.shape == (len(groups), len(SOURCE_CHANNELS[task]))
                     and arr.dtype.kind in 'iuf' and np.isfinite(arr).all() and (arr >= 0).all(),
                     f'invalid group MSE: {label}')
            arr = arr.astype(np.float64, copy=False)
            error = score.get('error')
            _require(type(error) in (float, int)
                     and np.isclose(error, np.sqrt(arr.mean()), rtol=1e-6, atol=1e-12),
                     f'pooled error mismatch: {label}')
            block.append(arr)
        data.append(block)
    return groups, np.asarray(data)


def _rmse(group_mean):
    """First component pools channels inside each seed's square root."""
    return np.sqrt(np.concatenate((group_mean.mean(axis=-1, keepdims=True), group_mean), axis=-1))


def _bootstrap(data, draws, rng):
    """Each replicate uses one vector of group multiplicities for the entire task."""
    m, s, g, c = data.shape
    matrix = np.ascontiguousarray(np.moveaxis(data, 2, 0).reshape(g, -1))
    result = np.empty((draws, m, c+1))
    for start in range(0, draws, 512):
        n = min(draws-start, 512)
        picked = rng.integers(g, size=(n, g))
        picked += g * np.arange(n)[:, None]
        counts = np.bincount(picked.ravel(), minlength=n*g).reshape(n, g)
        means = ((counts / g) @ matrix).reshape(n, m, s, c)
        result[start:start+n] = _rmse(means).mean(axis=2)
    return result


def _pairs(task, entries):
    # Compare P to every main baseline and each within-checkpoint intervention.
    for method, view in entries:
        if (view == 'main' and method != 'P') or (view != 'main' and method == 'P'):
            yield ('P', 'main'), (method, view)
    candidate = 'Innovation' if task == 'AR' else 'Spatial'
    for method, view in entries:
        if (method, view) != (candidate, 'main') and (task == 'AR' or view == 'main'):
            yield (candidate, 'main'), (method, view)
    if task == 'AR':
        yield ('Innovation', 'anchor'), ('GF', 'main')


def _interval(values):
    return np.quantile(values, (.025, .975)).tolist()


def _gain(left, right):
    return float(100 * (1 - left / right)) if right > 0 else None


def _task_rows(task, entries, data, draws, rng):
    per_seed = _rmse(data.mean(axis=2))
    means = per_seed.mean(axis=1)
    boot = _bootstrap(data, draws, rng)
    ranking, contrasts = [], []
    main = [i for i, (_, view) in enumerate(entries) if view == 'main']
    interventions = [i for i, (_, view) in enumerate(entries) if view != 'main']
    for k, src in enumerate(('all',) + SOURCE_CHANNELS[task]):
        common = dict(task=task, channel='overall' if k == 0 else f'ch{k-1}',
                      source_channel=src, groups=data.shape[2])
        point, draws_k = means[:, k], boot[:, :, k]
        for i in sorted(main, key=lambda j: point[j]) + interventions:
            method, view = entries[i]
            rank = int(1 + (point[main] < point[i]).sum()) if view == 'main' else None
            lo, hi = _interval(draws_k[:, i])
            row = dict(common, method=method, view=view, rank=rank,
                       rmse=float(point[i]), rmse_lo=lo, rmse_hi=hi)
            row.update({f'rmse_{seed}': float(x) for seed, x in zip(SEEDS, per_seed[i, :, k])})
            ranking.append(row)
        for left, right in _pairs(task, entries):
            i, j = entries.index(left), entries.index(right)
            a, b = per_seed[i, :, k], per_seed[j, :, k]
            x, y = draws_k[:, i], draws_k[:, j]
            lo, hi = _interval(x-y)
            gl, gh = _interval(100*(1-x/y)) if (y > 0).all() else (None, None)
            row = dict(common, left=left[0], left_view=left[1], right=right[0], right_view=right[1],
                       left_rmse=float(point[i]), right_rmse=float(point[j]),
                       delta=float(point[i]-point[j]), delta_lo=lo, delta_hi=hi,
                       gain_pct=_gain(point[i], point[j]), gain_lo=gl, gain_hi=gh,
                       seed_wins=int((a < b).sum()), seed_ties=int((a == b).sum()))
            for seed, u, v in zip(SEEDS, a, b):
                row[f'delta_{seed}'] = float(u-v)
                row[f'gain_pct_{seed}'] = _gain(u, v)
            contrasts.append(row)
    return ranking, contrasts


def analyze(doc, draws=10000, seed=20261215):
    """Return JSON-compatible tables from the parsed result object."""
    _require(draws >= 2 and seed >= 0, 'draws must be >= 2 and seed nonnegative')
    runs = {f'{t}-{m}-{s}' for t, methods in METHODS.items() for m in methods for s in SEEDS}
    for key in ('fits', 'scores'):
        _check_keys(doc.get(key), runs, key)
    ranking, contrasts, tasks = [], [], {}
    for index, (task, methods) in enumerate(METHODS.items()):
        entries = [(m, v) for m in methods for v in views(m)]
        groups, data = _tensor(doc, task, entries)
        if 'data' in doc:
            _require(doc['data'][task]['test']['groups'] == len(groups),
                     'group count differs from cohort: ' + task)
        tasks[task] = dict(groups=len(groups), methods=len(methods), scored_views=len(entries)*len(SEEDS),
                           source_channels=SOURCE_CHANNELS[task], rng_stream=index)
        rank, pairs = _task_rows(task, entries, data, draws, np.random.default_rng([seed, index]))
        ranking.extend(rank)
        contrasts.extend(pairs)
    return dict(fits=len(runs), seeds=SEEDS, tasks=tasks, draws=draws, seed=seed,
                numpy_version=np.__version__,
                metric='Standardized RMSE, equal groups and (overall) channels inside sqrt, then equal seeds.',
                ranks='Main views only. Lower is better. Equal values share the minimum rank.',
                intervals='Pointwise 95% percentile bootstrap of groups with replacement within task. '
                          'Shared draws across views, channels, methods and fixed seeds. '
                          'No adjustment for multiple comparisons or training-seed uncertainty.',
                comparison='Delta = left - right. Gain = 100 * (1 - left / right) on seed means. '
                           'Positive gain favors left. Undefined ratios and intervals with a zero '
                           'denominator are null.',
                ranking=ranking, contrasts=contrasts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261215, help='Bootstrap RNG seed')
    parser.add_argument('--sha256', help='Optional expected SHA-256 of input file')
    args = parser.parse_args(argv)
    raw = args.result.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    _require(not args.sha256 or args.sha256.lower() == digest, 'input SHA-256 mismatch')
    report = analyze(_read(raw), args.draws, args.seed)
    report['input_sha256'] = digest
    summary = json.dumps(report, indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=True)
    for key in ('ranking', 'contrasts'):
        with (args.out / (key+'.csv')).open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(report[key][0]))
            writer.writeheader()
            writer.writerows(report[key])
    (args.out / 'summary.json').write_text(summary+'\n', encoding='utf8')
    print(f"{report['fits']} fits, {len(report['ranking'])} estimates, "
          f"{len(report['contrasts'])} contrasts, {args.draws} group draws -> {args.out}")


if __name__ == '__main__':
    main()
