"""Paired decomposition of standardized MSE(P) - MSE(S).

    python -m zero423.followup.decompose results.zip --out decomposition.csv
    python -m zero423.followup.decompose --self-test

Positive effects increase error. Source and target split their interaction
equally at fixed P weights. The fit remainder compares P with both paths off
to separately trained S, including checkpoint selection. The interaction row
is diagnostic and must not be added again. No term identifies a causal effect.

The pooled row averages MSE before ratios across the three fixed seeds.
Resampling uses the same group indices for all seeds, views and channels.
Intervals are pointwise 95% percentiles conditional on models and support banks.
No multiplicity correction or training-seed uncertainty is included.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

if __package__:
    from .analyze import SEEDS, SOURCE_CHANNELS, _interval, _read, _require, _tensor
else:
    from analyze import SEEDS, SOURCE_CHANNELS, _interval, _read, _require, _tensor


ENTRIES = (('P', 'main'), ('P', 'noTargetPrivate'), ('P', 'noSourcePrivate'),
           ('P', 'neither'), ('S', 'main'))
TERMS = ('P_minus_S', 'source_private', 'target_private', 'fit_remainder', 'interaction')


def _effects(loss):
    """First subscript is the source switch. Work before any group averaging."""
    f11, f10, f01, f00, shared = loss
    total = f11 - shared
    source = ((f11-f01) + (f10-f00)) / 2
    target = ((f11-f10) + (f01-f00)) / 2
    fit = f00 - shared
    interaction = (f11-f10) - (f01-f00)
    tolerance = 32*np.finfo(float).eps*np.max(loss, axis=0)
    _require(np.all(np.abs(total-(source+target+fit)) <= tolerance),
             'group-level decomposition failed')
    return np.stack((total, source, target, fit, interaction, f11, shared))


def _unit_factors(doc, task, losses):
    """Verify a common squared conversion factor per channel from the receipts."""
    recorded = np.asarray([[doc['scores'][f'{task}-{m}-{s}'][v]['physical_rmse']
                            for s in SEEDS] for m, v in ENTRIES], dtype=float)
    mse = losses.mean(axis=2)
    _require(recorded.shape == mse.shape and np.isfinite(recorded).all()
             and (recorded >= 0).all(), 'invalid physical RMSE: '+task)
    physical = recorded**2
    denom = mse.sum(axis=(0, 1))
    factor = np.divide(physical.sum(axis=(0, 1)), denom,
                       out=np.zeros_like(denom), where=denom > 0)
    _require(np.isfinite(factor).all() and (factor[denom > 0] > 0).all()
             and np.allclose(mse*factor, physical, atol=0, rtol=1.e-6),
             'inconsistent physical scale: '+task)
    return factor


def _pool(a):
    # Last two dimensions are seed and channel. Never pool physical units.
    a = np.concatenate((a.mean(axis=-2, keepdims=True), a), axis=-2)
    return np.concatenate((a.mean(axis=-1, keepdims=True), a), axis=-1)


def _resample(effects, draws, rng):
    m, s, g, c = effects.shape
    matrix = np.ascontiguousarray(np.moveaxis(effects, 2, 0).reshape(g, -1))
    boot = np.empty((draws, m, s+1, c+1))
    for start in range(0, draws, 512):
        n = min(512, draws-start)
        ids = rng.integers(g, size=(n, g)) + np.arange(n)[:, None]*g
        counts = np.bincount(ids.ravel(), minlength=n*g).reshape(n, g)
        boot[start:start+n] = _pool(((counts/g) @ matrix).reshape(n, m, s, c))
    return boot


def decompose(doc, draws=10000, seed=20261215):
    """Return long-form CSV rows. Percentages use S MSE in the same block."""
    _require(draws >= 2 and seed >= 0, 'invalid bootstrap settings')
    rows = []
    for index, (task, channels) in enumerate(SOURCE_CHANNELS.items()):
        groups, loss = _tensor(doc, task, ENTRIES)
        if 'data' in doc:
            _require(doc['data'][task]['test']['groups'] == len(groups),
                     'cohort count mismatch: '+task)
        scales = _unit_factors(doc, task, loss)
        effects = _effects(loss)
        point = _pool(effects.mean(axis=2))
        boot = _resample(effects, draws, np.random.default_rng([seed, index]))
        # With no target readings, toggling the private path must leave the
        # predicted means unchanged. Aggregate signed effects can mask violations.
        switches = np.maximum(abs(loss[0]-loss[1]), abs(loss[2]-loss[3])).max(axis=1)
        switches = np.vstack((switches.max(axis=0), switches))
        switches = np.column_stack((switches.max(axis=1), switches))
        for i, block in enumerate(('pooled', *SEEDS)):
            for j, channel in enumerate(('all', *channels)):
                p, s = point[-2:, i, j]
                denominator = boot[:, -1, i, j]
                unit = scales[j-1] if j else None
                for k, term in enumerate(TERMS):
                    delta = point[k, i, j]
                    samples = boot[:, k, i, j]
                    lo, hi = _interval(samples)
                    # Undefined denominators never silently drop bootstrap draws.
                    pct_lo, pct_hi = (_interval(100*samples/denominator)
                                      if (denominator > 0).all() else (None, None))
                    rows.append(dict(
                        task=task, seed=block, groups=len(groups),
                        channel='overall' if j == 0 else f'ch{j-1}', source_channel=channel,
                        term=term, additive=term in TERMS[1:4],
                        p_mse=p, s_mse=s, delta_mse=delta, delta_lo=lo, delta_hi=hi,
                        pct_of_s=100*delta/s if s > 0 else None,
                        pct_lo=pct_lo, pct_hi=pct_hi,
                        physical_mse_factor=unit if unit else None,
                        physical_delta_mse=unit*delta if j else None,
                        physical_lo=unit*lo if j else None, physical_hi=unit*hi if j else None,
                        max_abs_target_switch_mse=switches[i, j],
                        null_target_exact=bool(switches[i, j] == 0) if task != 'AR' else None,
                        draws=draws, bootstrap_seed=seed, interval='paired group percentile 95%'))
    return rows


def _self_test():
    """Synthetic tests without checkpoints, source datasets or filesystem writes."""
    import unittest

    def fixture():
        doc = dict(fits={}, scores={})
        for task, channels in SOURCE_CHANNELS.items():
            for i, seed in enumerate(SEEDS):
                a = np.arange(1, 6.)[:, None] * np.arange(1, len(channels)+1)
                s = a*(i+1)**2
                source, fit = a, -a/2
                target, interaction = (2*a, 4*a) if task == 'AR' else (0, 0)
                f00 = s+fit
                fields = (f00+source+target+interaction, f00+source, f00+target, f00, s)
                for r, ((model, view), values) in enumerate(zip(ENTRIES, fields)):
                    name = f'{task}-{model}-{seed}'
                    doc['fits'][name] = dict(run=name, seed=seed)
                    doc['scores'].setdefault(name, {})[view] = dict(
                        groups=len(a), error=float(np.sqrt(values.mean())),
                        mse_by_group={str(k): values[k].tolist() for k in np.roll(np.arange(5), r)},
                        physical_rmse=(np.sqrt(values.mean(0))*np.arange(1, len(channels)+1)).tolist())
        return doc

    class TestDecomposition(unittest.TestCase):
        def test_interaction_and_pooled_denominator(self):
            rows = decompose(fixture(), 61)
            self.assertEqual(len(rows), 280)
            self.assertTrue(all(r['null_target_exact'] for r in rows if r['task'] != 'AR'))
            terms = {r['term']:r for r in rows if r['task'] == 'AR'
                     and r['seed'] == 'pooled' and r['channel'] == 'ch0'}
            np.testing.assert_allclose([r['delta_mse'] for r in terms.values()],
                                       [19.5, 9, 12, -1.5, 12])
            self.assertAlmostEqual(terms['source_private']['pct_of_s'], 900/14)
            for key in ('delta_mse', 'pct_of_s', 'physical_delta_mse'):
                self.assertAlmostEqual(terms['P_minus_S'][key],
                                       sum(r[key] for r in terms.values() if r['additive']))

        def test_paired_draws_and_unit_change(self):
            doc = fixture()
            rows = decompose(doc, 733, 41)
            def select(table):
                return next(r for r in table if r['task']=='AR' and r['seed']==89
                            and r['channel']=='ch1' and r['term']=='target_private')
            r = select(rows)
            ids = np.random.default_rng([41, 2]).integers(5, size=(733, 5))
            np.testing.assert_allclose([r['delta_lo'], r['delta_hi']],
                                       np.percentile(8*(1+ids).mean(1), [2.5, 97.5]))
            np.testing.assert_allclose([r['pct_lo'], r['pct_hi']], [100, 100])
            for views in doc['scores'].values():
                for view in views.values():
                    view['physical_rmse'][1] *= 1000
            changed = select(decompose(doc, 733, 41))
            for key in ('delta_mse', 'pct_of_s', 'pct_lo', 'pct_hi'):
                self.assertEqual(changed[key], r[key])
            self.assertAlmostEqual(changed['physical_delta_mse']/r['physical_delta_mse'], 1.e6)
            doc['scores']['AR-P-71']['main']['physical_rmse'][1] *= 2
            with self.assertRaisesRegex(ValueError, 'inconsistent physical'):
                decompose(doc, 7)

        def test_zero_reference(self):
            doc = fixture()
            v = doc['scores']['HX-S-71']['main']
            v.update(error=0., physical_rmse=[0.]*4, mse_by_group={str(i):[0.]*4 for i in range(5)})
            for r in decompose(doc, 19):
                if r['task']=='HX' and r['seed']==71:
                    self.assertEqual((r['pct_of_s'], r['pct_lo'], r['pct_hi']), (None,)*3)

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(TestDecomposition))
    if not result.wasSuccessful():
        raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', nargs='?', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261215)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args(argv)
    if args.self_test:
        return _self_test()
    if not args.result or not args.out or args.result.resolve() == args.out.resolve():
        parser.error('provide an input archive and a separate CSV via --out')
    raw = args.result.read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    _require(not args.sha256 or args.sha256.lower() == pin, 'input SHA-256 mismatch')
    rows = decompose(_read(raw), args.draws, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf8', newline='') as f:
        table = csv.DictWriter(f, fieldnames=[*rows[0], 'input_sha256'])
        table.writeheader()
        table.writerows(dict(r, input_sha256=pin) for r in rows)
    print(len(rows), 'rows ->', args.out)
    if any(r['null_target_exact'] is False for r in rows):
        print('WARNING: nonzero target switch on a task without target readings')


if __name__ == '__main__':
    main()
