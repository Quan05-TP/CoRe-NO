"""Export verified receipts from a completed production work directory.

Only result receipts are read. The trainer has already hashed the checkpoints
at freeze and scoring. This check compares those hashes, without loading models
or data. It recomputes point estimates, but only checks the shape and ordering
of the NumPy bootstrap intervals. Anonymous group losses permit a local rerun.
"""


def export423(root=None):
    import csv
    import hashlib
    import io
    import json
    import math
    import os
    from pathlib import Path
    import re
    import stat
    import tempfile
    import zipfile
    from collections import defaultdict

    base = Path.cwd() if root is None else Path(root).resolve(strict=True)
    job = base
    results = job / 'results'
    target = base / 'results423.zip'
    snapshot = {}
    payload = {}
    where = 'results'

    class Invalid(Exception):
        pass

    def require(condition, message):
        if not condition:
            raise Invalid(message)

    def sha(raw):
        return hashlib.sha256(raw).hexdigest()

    def encoded(doc):
        return json.dumps(doc, sort_keys=True, allow_nan=False, separators=(',', ':')).encode('ascii')

    def pin(value):
        return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value)

    def fingerprint(p):
        s = p.lstat()
        require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1, 'expected a private regular file')
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

    def read(name, limit=2 << 20):
        nonlocal where
        where = name
        # Only constants and run IDs bound to the pinned design reach this point.
        p = results / name
        require(p.parent == results or (p.parent.parent == results and
                stat.S_ISDIR(p.parent.lstat().st_mode)), 'invalid run directory')
        before = fingerprint(p)
        require(0 < before[2] <= limit, 'file size outside budget')
        with p.open('rb') as f:
            raw = f.read(limit + 1)
        require(len(raw) == before[2] and fingerprint(p) == before, 'file changed during read')
        snapshot[p] = before
        return raw

    def doc(name, limit=2 << 20, keep=False):
        raw = read(name, limit)
        obj = json.loads(raw)
        # Training writes JSON with the standard encoder. Canonical re-encoding
        # rejects duplicate keys, appended data, nonfinite floats and extra text.
        require(raw == (json.dumps(obj, allow_nan=False, indent=2) + '\n').encode('utf8'),
                'unexpected JSON encoding')
        if keep:
            payload[name] = raw
        return obj, sha(raw)

    def number(v):
        return type(v) in (float, int) and math.isfinite(v)

    def positive(v):
        return number(v) and v > 0

    def near(a, b):
        return number(a) and number(b) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)

    def average(seq):
        return math.fsum(seq) / len(seq)

    def table(name, rows):
        buf = io.StringIO(newline='')
        csv.writer(buf).writerows(rows)
        raw = read(name)
        require(raw == buf.getvalue().encode('utf8'), 'CSV disagrees with receipts')
        payload[name] = raw

    # No free-text fields are allowed in the exported histories or diagnostics.
    fields = set(('error physical_rmse groups cases mean_relative_l2 raw_normal_90_coverage '
                  'mean_standardized_width weather_cell_balanced cells pre_only height '
                  'reference_slab_heat_rms predicted_slab_heat_rms sensor_response_pair_rms '
                  'paired_field_signal_rms paired_response_error_rms paired_error_mse_by_family '
                  'refined_coarse_rmse refined_pair_count id ood families field_rmse '
                  'response_rmse response_signal_rms').split())

    def numeric_tree(obj):
        if isinstance(obj, dict):
            return obj.keys() <= fields and all(numeric_tree(v) for v in obj.values())
        if isinstance(obj, list):
            return all(numeric_tree(v) for v in obj)
        return number(obj) or type(obj) is bool

    def views(task):
        if task == 'XC':
            return {'0', '1', '4', '16'}
        if task in ('OP', 'OD', 'ON'):
            masks = ('C256', 'G256', 'L256', 'U1024')
            return {'test', 'confirm'} | {prefix + m for prefix in ('view_', 'confirm_view_') for m in masks}
        if task == 'CH':
            return {'test', 'test_pre', 'test_2x', 'test_4x'}
        if task in ('AA', 'AG', 'AR'):
            return {'test', 'view_NoTaps'}
        return {'test'}

    def validate_fit(rec, name, tree, seed):
        require(set(rec) == set('run seed parameters history checkpoint sha256 seconds peak_bytes'.split())
                and rec['run'] == name and rec['seed'] == seed and pin(rec['sha256'])
                and positive(rec['seconds']), 'fit identity or metadata')
        h = rec['history']
        if tree:
            require(rec['checkpoint'] == 'best.ubj' and rec['parameters'] is rec['peak_bytes'] is None
                    and len(h) == 1 and set(h[0]) == {'step', 'validation'} and h[0]['step'] == 350
                    and numeric_tree(h[0]['validation']), 'tree receipt')
            return h[0]['validation']['error']
        require(rec['checkpoint'] == 'best.pt' and positive(rec['parameters']) and positive(rec['peak_bytes'])
                and [r['step'] for r in h] == list(range(500, 5001, 500)), 'fit schedule or checkpoint')
        for epoch in h:
            values = epoch['validation']
            require(set(epoch) == {'step', 'validation', 'train_loss', 'score'}
                    and number(epoch['train_loss']) and numeric_tree(values)
                    and len(values) == (3 if name.startswith('XC-') else 1)
                    and near(epoch['score'], average([v['error'] for v in values])), 'validation receipt')
        return min(r['score'] for r in h)

    group_order = {}
    pooled = defaultdict(list)

    def observe(task, method, view, v, val):
        primary = v.get('core', v)
        by = primary['mse_by_group']
        keys = sorted(by)
        require(keys and len(keys) == primary['groups'] and
                group_order.setdefault((task, view), keys) == keys, 'inconsistent paired groups')
        channels = len(primary['physical_rmse'])
        require(channels > 0 and all(len(m) == channels and all(number(x) and x >= 0 for x in m)
                                     for m in by.values()), 'invalid group losses')
        mse = [average(by[k]) for k in keys]
        require(near(math.sqrt(average(mse)), primary['error']), 'primary metric mismatch')
        # report.py compares XC on the common physical scale after normalization.
        factor = ((primary['physical_rmse'][0] / primary['error']) ** 2
                  if task == 'XC' and primary['error'] else 1.)
        pooled[task, view, method].append((val, average(mse) * factor))
        # Group identifiers are intentionally omitted. Ordering is the sorted
        # original order, checked across every method and seed of this task/view.
        extra = {k: v[k] for k in ('weather_cell_balanced', 'raw_normal_90_coverage',
                                    'mean_standardized_width', 'cases') if k in v}
        if 'thermal' in v:
            require(v['thermal']['view'] == view, 'thermal view mismatch')
            extra['thermal_stats'] = {k: x for k, x in v['thermal'].items() if k != 'view'}
        require(all(numeric_tree(x) for x in extra.values()) and numeric_tree(primary['physical_rmse'])
                and number(v['error']) and ('mean_relative_l2' not in v or numeric_tree(v['mean_relative_l2'])),
                'unexpected metric type')
        return dict(group_mse=mse, physical_factor=factor, **extra)

    def stats(obj, ratio, reference=None):
        expected = {'reduction_pct', 'bootstrap95_pct'}
        if reference is not None:
            expected.add('reference')
            require(obj['reference'] == reference, 'reference model mismatch')
        lo, hi = obj['bootstrap95_pct']
        require(set(obj) == expected and near(obj['reduction_pct'], 100 * (1 - ratio))
                and number(lo) and number(hi) and lo <= hi, 'point estimate or interval mismatch')

    def check_summary(summary):
        require(set(summary) == {'scope', 'contrasts', 'three_task_primary'}
                and summary['scope'] == ('Conditional paired group bootstrap, fixed fits, '
                                         'exploratory per-task intervals without multiplicity adjustment.'),
                'summary scope')
        require(all(len(values) == 3 for values in pooled.values()), 'missing replicate')
        means = {k: (average([v for v, _ in a]), average([e for _, e in a])) for k, a in pooled.items()}
        contrasts = summary['contrasts']
        ratios = {}
        for task, view in group_order:
            candidates = [(v[0], k[2]) for k, v in means.items()
                          if k[:2] == (task, view) and k[2] not in ('P', 'S', 'I')]
            ref = min(candidates)[1]
            ratio = math.sqrt(means[task, view, 'P'][1] / max(1e-20, means[task, view, ref][1]))
            label = task + '/' + view
            stats(contrasts[label], ratio, ref)
            ratios[label] = ratio
        require(set(contrasts) == set(ratios), 'contrast set mismatch')
        primary = (ratios['LDC/test'] * ratios['HX/test'] * ratios['AR/test']) ** (1 / 3)
        stats(summary['three_task_primary'], primary)

    def publish():
        nonlocal where
        where = target.name
        payload['SHA256SUMS'] = ''.join(sha(payload[k]) + '  ' + k + '\n' for k in sorted(payload)).encode('ascii')
        # Build with fixed timestamps so reruns have the same checksum. Never
        # overwrite a pre-existing result or publish a partially written ZIP.
        with tempfile.TemporaryDirectory(dir=base, prefix='.audit423-') as tmp:
            staged = Path(tmp) / 'result.zip'
            with zipfile.ZipFile(staged, 'x') as z:
                for k, data in sorted(payload.items()):
                    z.writestr(zipfile.ZipInfo(k), data, compress_type=zipfile.ZIP_DEFLATED)
            with zipfile.ZipFile(staged) as z:
                require(z.testzip() is None, 'ZIP CRC')
            require(all(fingerprint(p) == mark for p, mark in snapshot.items()), 'input changed during audit')
            size = staged.stat().st_size
            digest = sha(staged.read_bytes())
            try:
                os.link(staged, target)
            except FileExistsError:
                require(fingerprint(target)[2] == size and sha(target.read_bytes()) == digest,
                        'different export already exists; preserved')
        print(target.name, size, 'bytes', 'SHA256', digest)
        return digest

    try:
        require(all(stat.S_ISDIR(d.lstat().st_mode) for d in (job, results)), 'invalid result path')
        state, _ = doc('rolling.json', keep=True)
        if state['state'] != 'complete':
            phase = state['state']
            if phase not in ('training', 'checking', 'frozen', 'waiting', 'paused', 'failed', 'scoring'):
                phase = 'pending'
            print('No export.', phase, 'fits', int(state['fits']), '/ 423',
                  'failed', len(state.get('failed', {})), 'waiting', len(state.get('waiting', [])))
            return
        tasks = 'AA AF AG AR AR0 CH HX HXN LC LDC LDN LK LR OD ON OP RD RN RP RW'.split()
        require(set(state) == {'state', 'fits', 'total', 'verified', 'updated'}
                and state['fits'] == state['total'] == 423 and state['verified'] == tasks
                and positive(state['updated']), 'incomplete final status')
        manifest, manifest_hash = doc('manifest.json', keep=True)
        # Canonical hashes of schedule.design(), rolling.signature() and the
        # twelve pilot IDs in the fixed production command.
        fixed = {
            'runs': '40a9334d5cd46e522a48a28be093f06258c81ee77a4c8c0ea0d5a5ea825009a5',
            'code': 'a55e9d58e15bb919b872f7ff6154c72be4ba9e7acc6c1eb06a94c043c2608f12',
            'config': '111e060e536c3709cff21a5557c925b329728dcb3d755af3c71d07e2b233b87a',
        }
        require(set(manifest) == set(fixed) | {'data', 'smoke'} and manifest['smoke'] is False
                and sorted(manifest['data']) == tasks and all(map(pin, manifest['data'].values())), 'data pins')
        for key, expected in fixed.items():
            allowed = {expected}
            if key == 'code':
                allowed.add('8b7212239b57acf71d5434bc85785fdd4e0d6705ea9b6b23cb59bbc12cdca4f8')  # LF checkout of 93497db
            require(sha(encoded(manifest[key])) in allowed, 'unexpected production ' + key)
        runs = manifest['runs']
        freeze, _ = doc('freeze.json', 32 << 20, keep=True)
        require(set(freeze) == {'models', 'manifest_sha256'} and freeze['manifest_sha256'] == manifest_hash
                and set(freeze['models']) == set(runs), 'global freeze mismatch')
        pilot, _ = doc('pilot.json', keep=True)
        require(sha(encoded(list(pilot))) == 'ad8d09a0fc1eb2d9da7db63bc7828bd6414b38601d8835eb139321aac269909a',
                'pilot design')
        timings = [['task', 'method', 'minutes']]
        metrics = [('task method seed view validation primary_nrmse all_nrmse groups fit_wall_s peak_bytes '
                    'primary_physical_rmse all_mean_relative_l2').split()]
        receipts = {}
        for name in runs:
            task, method, seed = name.split('-')
            fit, fit_hash = doc(name + '/fit.json')
            require(fit == freeze['models'][name], 'post-freeze change')
            val = validate_fit(fit, name, method == 'XGB', int(seed))
            if name in pilot:
                require(fit['seconds'] == pilot[name], 'pilot time mismatch')
                timings.append([task, method, pilot[name] / 60])
            score, score_hash = doc(name + '/scores.json', 8 << 20)
            require(set(score) == {'run', 'checkpoint_sha256', 'views'} and score['run'] == name
                    and score['checkpoint_sha256'] == fit['sha256'] and set(score['views']) == views(task),
                    'score identity, model or views')
            receipt = receipts[name] = dict(fit_sha256=fit_hash, score_sha256=score_hash,
                                             checkpoint_sha256=fit['sha256'], views={})
            for view, v in score['views'].items():
                receipt['views'][view] = observe(task, method, view, v, val)
                primary = v.get('core', v)
                metrics.append([task, method, seed, view, val, primary['error'], v['error'],
                                primary['groups'], fit['seconds'], fit['peak_bytes'],
                                json.dumps(primary['physical_rmse']), json.dumps(v.get('mean_relative_l2'))])
        table('pilot.csv', timings)
        table('metrics.csv', metrics)
        summary, _ = doc('summary.json', keep=True)
        check_summary(summary)
        payload['score_receipts.json'] = encoded(receipts)
        payload['audit.json'] = encoded(dict(
            fits=len(runs), scores=len(receipts), metric_rows=len(metrics)-1, contrasts=len(group_order),
            group_mse='Primary standardized MSE averaged over channels in paired sorted group order. '
                      'Multiply by physical_factor before pooling for report contrasts.',
            checked='Receipt identities and hashes, CSV reconstruction, reference selection and point estimates.',
            limits='Interval endpoints checked for finite order only. No checkpoint or raw data re-read.'))
        digest = publish()
        print('Verified', len(receipts), 'fits and scores,', len(metrics)-1, 'metrics,',
              len(group_order), 'contrasts. Three-task reduction (%)', summary['three_task_primary'])
        return digest
    except Invalid as exc:
        print('No new export.', where, str(exc))
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, RecursionError) as exc:
        print('No new export.', where, type(exc).__name__)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", help="Directory containing results/rolling.json")
    raise SystemExit(0 if export423(parser.parse_args().work) else 1)
