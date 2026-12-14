"""Synthetic CPU-only checks of all 96 fits, 135 scores and paired summaries."""
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np

if __package__:
    from . import analyze
else:
    import analyze


def synthetic(counts=(7, 8, 9)):
    """Deliberately vary group order, seed scale, and heterogeneity by method."""
    doc = {'fits': {}, 'scores': {}}
    rng = np.random.default_rng(341)
    for t, task in enumerate(('LDC', 'HX', 'AR')):
        methods = 'P S I PM DK NP B ' + ('GF T Innovation' if task == 'AR' else 'G C Spatial IDW')
        n, c = counts[t], 3 if task == 'LDC' else 4
        for s, seed in enumerate((71, 89, 107)):
            for m, method in enumerate(methods.split()):
                run = f'{task}-{method}-{seed}'
                doc['fits'][run] = dict(run=run, seed=seed)
                scores = doc['scores'][run] = {}
                views = ['main']
                if method == 'P':
                    views += ['noSourcePrivate', 'noTargetPrivate', 'neither']
                if method == 'Innovation':
                    views += ['anchor', 'raw', 'permuted', 'noReadings']
                for v, view in enumerate(views):
                    arr = rng.lognormal(size=(n, c)) * (s+1)**3 * (m+1) / (v+1)
                    scores[view] = dict(groups=n, error=float(np.sqrt(arr.mean())),
                                        physical_rmse=(2*np.sqrt(arr.mean(0))).tolist(),
                                        mse_by_group={f'g{i}': arr[i].tolist() for i in rng.permutation(n)})
                if method == 'Innovation':
                    scores['anchor'] = doc['scores'][f'AR-GF-{seed}']['main']
                    scores['noReadings'] = scores['anchor']
    return doc


def find(rows, **where):
    row, = (r for r in rows if all(r[k] == v for k, v in where.items()))
    return row


class TestAnalyze(unittest.TestCase):
    def test_archive_freeze(self):
        doc = synthetic()
        members = {}
        def add(key, obj):
            members[key] = json.dumps(obj).encode('utf8')
            return hashlib.sha256(members[key]).hexdigest()
        def pack():
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as z:
                for k, v in members.items():
                    z.writestr(k+'.json', v)
            return buffer.getvalue()
        inputs = {t: dict(test=dict(groups=n)) for t, n in zip(('LDC', 'HX', 'AR'), (7, 8, 9))}
        doc['design'] = {'steps': 2500}
        doc['data'] = {k: dict(test=dict(v['test'], sha256='fixture')) for k, v in inputs.items()}
        doc['freeze'] = add('freeze', dict(design=add('design', doc['design']),
                                           inputs=add('inputs', inputs), fits=doc['fits']))
        add('full', doc['data'])
        add('result', doc)
        self.assertEqual(analyze._read(pack()), doc)
        doc['fits']['HX-P-71']['seed'] = 101
        add('result', doc)
        with self.assertRaisesRegex(ValueError, 'frozen'):
            analyze._read(pack())
        members['inputs'] += b' '
        with self.assertRaisesRegex(ValueError, 'inputs hash'):
            analyze._read(pack())

    def test_cli(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'result.json'
            out = Path(temp) / 'report'
            raw = json.dumps(synthetic()).encode('utf8')
            path.write_bytes(raw)
            pin = hashlib.sha256(raw).hexdigest()
            args = [str(path), '--out', str(out), '--draws', '29', '--sha256']
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                analyze.main(args + ['wrong'])
            self.assertFalse(out.exists())
            analyze.main(args + [pin])
            report = json.loads((out / 'summary.json').read_bytes())
            self.assertEqual(report['input_sha256'], pin)
            self.assertEqual(report['fits'], 96)
            self.assertEqual(sum(t['scored_views'] for t in report['tasks'].values()), 135)
            self.assertEqual(report['draws'], 29)
            for key, count in [('ranking', 211), ('contrasts', 352)]:
                with (out / (key+'.csv')).open(encoding='utf8', newline='') as f:
                    table = list(csv.DictReader(f))
                self.assertEqual(len(table), count)
                self.assertEqual(len(report[key]), count)
                self.assertEqual(list(table[0]), list(report[key][0]))
            self.assertEqual(path.read_bytes(), raw)

    def test_pairing_against_direct_resampling(self):
        doc = synthetic()
        n, draws, seed = 7, 581, 298
        report = analyze.analyze(doc, draws=draws, seed=seed)
        # Independent reference path. Gather actual rows including repeats for each
        # bootstrap replicate, preserving the three fixed seeds and model pairing.
        ids = np.random.default_rng([seed, 0]).integers(n, size=(draws, n))
        for channel in ('overall', 'ch1'):
            def reference(method):
                by_seed = []
                for s in (71, 89, 107):
                    losses = doc['scores'][f'LDC-{method}-{s}']['main']['mse_by_group']
                    a = np.asarray([losses[f'g{i}'] for i in range(n)])
                    by_seed.append(a.mean(1) if channel == 'overall' else a[:, 1])
                values = np.asarray(by_seed)
                return np.sqrt(values.mean(1)), np.sqrt(values[:, ids].mean(2)).mean(0)
            a, x = reference('P')
            b, y = reference('S')
            rank = find(report['ranking'], task='LDC', channel=channel, method='P', view='main')
            self.assertAlmostEqual(rank['rmse'], a.mean())
            self.assertNotAlmostEqual(rank['rmse'], np.sqrt((a**2).mean()))
            np.testing.assert_allclose([rank[f'rmse_{s}'] for s in (71, 89, 107)], a)
            np.testing.assert_allclose([rank['rmse_lo'], rank['rmse_hi']], np.percentile(x, [2.5, 97.5]))
            row = find(report['contrasts'], task='LDC', channel=channel, left='P', right='S')
            self.assertAlmostEqual(row['delta'], a.mean()-b.mean())
            self.assertAlmostEqual(row['gain_pct'], 100*(1-a.mean()/b.mean()))
            self.assertEqual(row['seed_wins'], int((a < b).sum()))
            np.testing.assert_allclose([row['delta_lo'], row['delta_hi']], np.percentile(x-y, [2.5, 97.5]))
            np.testing.assert_allclose([row['gain_lo'], row['gain_hi']], np.percentile(100*(1-x/y), [2.5, 97.5]))

    def test_controls_and_ranking(self):
        report = analyze.analyze(synthetic(), draws=31)
        for task in ('LDC', 'HX', 'AR'):
            ranking = [r for r in report['ranking'] if r['task'] == task and r['channel'] == 'overall']
            main = [r for r in ranking if r['view'] == 'main']
            self.assertEqual([r['rmse'] for r in main], sorted(r['rmse'] for r in main))
            self.assertEqual([r['rank'] for r in main], list(range(1, len(main)+1)))
            self.assertTrue(all(r['rank'] is None for r in ranking if r['view'] != 'main'))
            pairs = [r for r in report['contrasts'] if r['task'] == task and r['channel'] == 'overall']
            self.assertEqual({r['right_view'] for r in pairs if r['left'] == r['right'] == 'P'},
                             {'noSourcePrivate', 'noTargetPrivate', 'neither'})
            if task != 'AR':
                self.assertEqual({r['right'] for r in pairs if r['left'] == 'Spatial'},
                                 {r['method'] for r in main} - {'Spatial'})
            else:
                self.assertEqual({r['right_view'] for r in pairs if r['left'] == r['right'] == 'Innovation'},
                                 {'anchor', 'raw', 'permuted', 'noReadings'})
                anchor = find(pairs, left='Innovation', left_view='anchor', right='GF')
                self.assertEqual(anchor['seed_ties'], 3)
                for key in ('delta', 'delta_lo', 'delta_hi', 'gain_pct', 'gain_lo', 'gain_hi'):
                    self.assertEqual(anchor[key], 0.)

    def test_invalid_results(self):
        for issue in ('run', 'fit', 'view', 'shape', 'groups', 'error', 'negative', 'nan'):
            doc = synthetic()
            run = 'LDC-P-71'
            score = doc['scores'][run]['main']
            by = score['mse_by_group']
            if issue == 'run':
                doc['fits'].pop(run)
            elif issue == 'fit':
                doc['fits'][run]['seed'] = 72
            elif issue == 'view':
                doc['scores'][run].pop('neither')
            elif issue == 'shape':
                by['g0'].pop()
            elif issue == 'groups':
                by['different'] = by.pop('g1')
            elif issue == 'error':
                score['error'] += 1
            else:
                by['g0'][0] = -1 if issue == 'negative' else float('nan')
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                analyze.analyze(doc, draws=4)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            json.loads('{"k": 1, "k": 2}', object_pairs_hook=analyze._unique)

    def test_zero_reference_error(self):
        doc = synthetic()
        for seed in (71, 89, 107):
            score = doc['scores'][f'HX-S-{seed}']['main']
            for arr in score['mse_by_group'].values():
                arr[:] = [0]*4
            score['error'] = 0.
        report = analyze.analyze(doc, draws=17)
        row = find(report['contrasts'], task='HX', channel='overall', left='P', right='S')
        self.assertGreater(row['delta'], 0)
        for key in ('gain_pct', 'gain_lo', 'gain_hi'):
            self.assertIsNone(row[key])
        json.dumps(report, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
