"""Paired comparisons for the extended controls, preserving the first archive."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

if __package__:
    from .analyze import SEEDS, METHODS, _bootstrap, _unique, _read, _require, _rmse
else:
    from analyze import SEEDS, METHODS, _bootstrap, _unique, _read, _require, _rmse


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read_more(first, raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        keys = ['result.json', 'design.json', 'freeze.json']
        _require(sorted(z.namelist()) == sorted(keys), 'unrecognized supplement')
        content = [z.read(k) for k in keys]
    data, design, freeze = [json.loads(b, object_pairs_hook=_unique) for b in content]
    _require(digest(content[2]) == data['freeze'] and digest(content[1]) == freeze['design']
             and design == data['design'] and freeze['fits'] == data['fits'], 'invalid supplement freeze')
    _require(design['original'] == first['freeze'] and design['data'] == first['data'],
             'supplement uses a different cohort')
    _require(design['config'] == dict(first['design']['config'], steps=5000), 'schedule changed')
    _require(all(design['source'][k] == v for k,v in first['design']['source'].items()), 'review source changes')
    _require(len(data['fits']) == 18 and len(data['controls']) == 23, 'missing jobs')
    _require(set(data['fits']) == set(data['scores']) == {r['run'] for r in design['rows']}
             and set(data['controls']) == {r['run'] for r in design['controls']}, 'job ids differ')
    for k, item in data['fits'].items():
        _require(item['run'] == k and item['history'][-1]['step'] == 5000, 'incomplete training')
        if '-Innovation-' in k:
            score = data['scores'][k]
            _require(score['anchor'] == score['noReadings'], 'missing data intervention')
    return data


def records(first, more, task, s):
    a, b, extra = first['scores'], more['scores'], more['controls']
    result = {m+'2500': a[f'{task}-{m}-{s}']['main'] for m in METHODS[task]}
    y = extra[f'{task}-B-{s}']
    _require(np.isclose(y['banks'][0], result['B2500']['error'], rtol=2.e-5), 'changed B first bank')
    result['B2500x3'] = y['main']
    if task == 'AR':
        for method in ('GF','LANO','Innovation'):
            for name, entry in b[f'AR-{method}-{s}'].items():
                result[method+'5000'+('' if name == 'main' else '.'+name)] = entry
        result.update(b[f'AR-GF0-{s}']['results'])
    else:
        for method in ('Spatial','IDW'):
            updated = extra[f'{task}-{method}-{s}']['main']
            _require(np.isclose(updated['error'], result[method+'2500']['error'], rtol=1.e-5), 'changed grid')
            result[method+'2500'] = updated
        long = 'C' if task == 'LDC' else 'G'
        result[long+'5000'] = b[f'{task}-{long}-{s}']['main']
        result.update(extra[task+'-Control-0'])
    return result


def arrays(first, more, task):
    recs = [records(first, more, task, s) for s in SEEDS]
    names = list(recs[0])
    ids = sorted(recs[0][names[0]]['mse_by_group'])
    _require(len(ids) == first['data'][task]['test']['groups'], 'missing cases')
    data, variance = [], []
    for name in names:
        rows = []
        for rec in recs:
            v = rec[name]
            _require(sorted(v['mse_by_group']) == ids, 'unaligned group ids')
            x = np.array([v['mse_by_group'][i] for i in ids])
            _require(np.isfinite(x).all() and (x >= 0).all() and np.isclose(x.mean()**.5, v['error']),
                     'invalid group errors')
            if 'variation_mse' in v:
                _require(np.allclose(np.add(v['mean_mse'], v['variation_mse']), x.mean(0)), 'decomposition')
            rows.append(x)
        data.append(rows)
        if 'variation_mse' in recs[0][name]:
            stat, dynamic, energy = (np.mean([rec[name][k] for rec in recs]) for k in
                                      ('mean_mse','variation_mse','variation_energy'))
            variance.append(dict(task=task, method=name, mean_field_rmse=stat**.5,
                                 fluctuation_rmse=dynamic**.5, mean_fraction=stat/(stat+dynamic),
                                 fluctuation_r2=1-dynamic/energy))
    return names, np.array(data), variance


def pairs(task):
    if task == 'AR':
        for x in ['Innovation5000', 'Pressure','MixPressure']:
            for y in ['S2500','T2500','GF5000','GF0','LANO5000','Kutta','Shifted','Stream']:
                yield x, y
        for name in ('anchor', 'permuted','raw'):
            yield 'Innovation5000', 'Innovation5000.'+name
        for x, y in [('MixPressure','MixKutta'),('MixPressure','MixShifted'),('Kutta','GF0'),
                     ('GF5000','GF0'), ('Pressure','Innovation5000')]:
            yield x, y
    else:
        long = 'C5000' if task == 'LDC' else 'G5000'
        for x in ['Geometry','Spatial2500','IDW2500']:
            for y in [long, 'C2500','G2500','Spatial2500','IDW2500','GeometryIDW','SpatialRidge',
                      'SingleKernel','SpatialMean','IDWRidge','B2500x3']:
                if x != y:
                    yield x, y


def analyze(first, more, out, draws):
    rng = np.random.default_rng(20261215)
    comparisons, estimates, variances = [], [], []
    for t in ('LDC','HX','AR'):
        names, data, var = arrays(first, more, t)
        variances.extend(var)
        per_seed = _rmse(data.mean(2))
        values = per_seed.mean(1)
        samples = _bootstrap(data, draws, rng)
        for c in range(values.shape[1]):
            col = 'overall' if not c else 'ch'+str(c-1)
            for i in np.argsort(values[:, c]):
                se = per_seed[i, :, c]
                estimates.append(dict(task=t, channel=col, method=names[i], rmse=values[i,c],
                                      pooled=np.sqrt((se**2).mean()), seed71=se[0], seed89=se[1], seed107=se[2]))
            for left, right in pairs(t):
                i, j = names.index(left), names.index(right)
                ci = np.quantile(100*(1-samples[:, i, c]/samples[:, j, c]), [.025,.975])
                gains = 100*(1-per_seed[i, :, c]/per_seed[j, :, c])
                comparisons.append(dict(task=t, channel=col, left=left, right=right,
                                        gain_pct=100*(1-values[i,c]/values[j,c]), lo=ci[0], hi=ci[1],
                                        seed71=gains[0], seed89=gains[1], seed107=gains[2],
                                        groups=data.shape[2], draws=draws))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('combined',estimates),('comparisons',comparisons),('variation',variances)]:
        with (out/(name+'.csv')).open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(len(estimates), 'estimated errors and', len(comparisons),'fixed-seed paired contrasts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('supplement', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=10000)
    args = parser.parse_args()
    a, b = args.first.read_bytes(), args.supplement.read_bytes()
    print(digest(a), digest(b))
    first = _read(a)
    analyze(first, read_more(first, b), args.out, args.draws)
