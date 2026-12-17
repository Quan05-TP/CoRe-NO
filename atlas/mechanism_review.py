"""Read-only audit and mechanism contrasts for a complete Atlas score export.

From the checkout, run:
    python -B -m atlas.mechanism_review --run RUN --out NEW_DIR
    python -B -m atlas.mechanism_review --run RUN --audit-only

To avoid changing a live source inventory, launch a copy of this file outside
the training packages with PYTHONPATH pointing to the pinned checkout. No
training data, raw test fields, checkpoints or official report are required.
The coordinator verifies weights while scoring. This audit verifies its
receipts and file contents, and cannot independently attest the runtime.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from atlas import merge, report, run


# Row counts follow atlas.public.COUNTS and atlas.twins._jobs. CY trajectories
# contribute 16 windows each. A twin group contains two worlds.
CASES = dict(AR=496, CY=1600, LDC=988, HX=310, EL=256, PO=256, Lake=748)
TWIN = {'Darcy', 'Transport'}
SENSORS = TWIN | {'AR', 'CY'}
CHANNELS = dict(HX=4, LDC=3)
VARIANTS = {
    'NoClosure': 'coarse-fine moment and response closure',
    'BoundaryOnly': 'interior probes in closure loss',
    'EnergyRank': 'learned rank and distortion loss versus energy ranking',
    'NoCompression': 'rank compression with distortion loss',
    'OneComponent': 'four mixture components versus one',
    'FlatTree': 'intermediate tree levels',
    'NoGain': 'gain calibration and shared acquisition head',
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def inventory(root, rows):
    """Read filenames only. Missing artifacts never count as low error."""
    fits = {r['id'] for r in rows if r['stage'] == 'fit'}
    all_rows = {r['id'] for r in rows}
    status = {'freeze': (root/'freeze.json').is_file(), 'lock': (root/'lock.json').is_file()}
    for folder, suffix, ids in [('done', '.json', all_rows), ('scored', '.json', fits),
                                ('scores', '.csv', fits)]:
        have = {f.stem for f in (root/folder).glob('*'+suffix) if f.is_file()}
        status[folder] = dict(expected=len(ids), present=len(ids & have),
                              missing=sorted(ids-have), unexpected=sorted(have-ids))
    # Retained error logs can remain after successful recovery.
    status['failure_logs'] = sorted(p.stem for p in (root/'failure').glob('*.json'))
    status['files_present'] = status['freeze'] and status['lock'] and all(
        not status[k]['missing'] and not status[k]['unexpected'] for k in ('done','scored','scores'))
    return status


def verify(root, rows):
    info = inventory(root, rows)
    check(info['files_present'], 'incomplete or foreign export, rerun with --audit-only')
    lock = read(root/'lock.json')
    check(lock.get('smoke') == 0 and lock.get('manifest') == run.digest(run.MATRIX)
          and lock.get('ids') == [r['id'] for r in rows], 'diagnostic or wrong manifest')
    pins = lock['inputs']
    check(set(pins) == set(CASES) | TWIN and all(merge.SHA.fullmatch(x) for x in pins.values()),
          'invalid data pins')
    check(lock.get('code') and all(merge.SHA.fullmatch(x) for x in lock['code'].values()),
          'missing source pins')
    frozen = read(root/'freeze.json')
    check(set(frozen) == set(lock['ids']), 'incomplete freeze')
    done, steps = {}, {}
    for r in rows:
        key = r['id']
        d = read(root/'done'/(key+'.json'))
        merge._row(d, r, done)
        skipped = d.get('skipped_batches', [])
        check(isinstance(skipped,list) and len(skipped) <= 3 and
              all(type(i) is int and 0 <= i < d['steps'] for i in skipped) and
              skipped == sorted(set(skipped)) and
              d.get('updates',d['steps']) == d['steps']-len(skipped), 'update count '+key)
        done[key] = d
        if r['track'] == 'exposure':
            check(500 <= d['steps'] <= 5000 and not skipped, 'exposure updates '+key)
            case = r['task'], r['seed']
            steps[case] = min(steps.get(case, 5000), 500*(d['steps']//500))
    for r in rows:
        key = r['id']
        expected = dict(done[key], path=f'weights/{key}.pt')
        if r['track'] == 'exposure':
            n = steps[r['task'], r['seed']]
            h = frozen[key]['sha256']
            check(n >= 500 and merge.SHA.fullmatch(h), 'bad exposure checkpoint '+key)
            expected.update(path=f'state/{key}.{n}.pt', sha256=h, shared_step=n)
        check(frozen[key] == expected, 'changed freeze or training receipt '+key)
        if r['stage'] == 'fit':
            receipt = read(root/'scored'/(key+'.json'))
            check(receipt['key'] == key and receipt['score'] == run.digest(root/'scores'/(key+'.csv')),
                  'changed score or receipt '+key)
    info.update(manifest=lock['manifest'], lock_sha256=run.digest(root/'lock.json'),
                freeze_sha256=run.digest(root/'freeze.json'),
                migration_log=(root/'migration.json').is_file(),
                imports_log=(root/'imports.json').is_file())
    return info, frozen


def layers(task):
    if task not in TWIN:
        return {'main': CASES[task]}
    sizes = {'null': 256}
    for name in ('main','recombine4','topology4','long8'):
        sizes[name] = 512
        for n in (2,4):
            sizes[f'{name}_mesh{n}'] = 128
    return sizes


def expected_panels(row):
    """Main and deterministic secondary views emitted by atlas.evaluate."""
    panels = {}
    for task in report._targets(row):
        contexts = ('0','16','64') if row['track']=='heldout' else ('0',)
        for layer, count in layers(task).items():
            for context in contexts:
                panels[task,layer,'main',context] = count
                if task == 'CY':
                    panels[task,layer,'persistence_tplus8_frames',context] = count
            if row['track'] != 'single' or layer == 'null' or '_mesh' in layer:
                continue
            views = set()
            if task in SENSORS:
                views.update(('uniform0','noise1','noise5','half_outage'))
                views.update(f'{p}{i}' for p in ('uniform','gp','greedy','random')
                             for i in (1,2,4,8,16))
                views.update(f'active{i}' for i in range(17))
                if row['model'] in ('QPE','GlobalGaussian'):
                    views.update(f'shared{i}' for i in range(17))
            if row['model'] == 'QPE':
                views.update(('rank4','rank8','rank12','rank16','rank20','swap_partition'))
                if task in SENSORS:
                    views.add('reverse_sites')
            for view in views:
                panels[task,layer,view,'0'] = 64 if task in TWIN else 32
    return panels


def load_panels(root, rows, frozen):
    data = defaultdict(lambda: defaultdict(dict))
    signatures = {}
    for row in rows:
        if row['stage'] != 'fit':
            continue
        name = row['id']
        expected = expected_panels(row)
        path = root/'scores'/(name+'.csv')
        for key, stats, signature, rmse in report.aggregate(path):
            task, layer, view, ctx = key
            check(expected.pop(key, None) == stats['cases'], f'{name} wrong panel or row count {key}')
            # Main and secondary scores use different populations. Every
            # model must use the same group/entity/window inventory per view.
            check(signatures.setdefault(key, signature) == signature, f'unpaired {name} {key}')
            if view != 'main' or layer != 'main':
                continue
            if task in CHANNELS:
                check(stats['points'] == {'HX':627,'LDC':841}[task], 'wrong central mesh '+name)
                for metric in ['deep','mean_bias',*(f'channel{i}' for i in range(CHANNELS[task]))]:
                    check(np.isfinite(stats[metric]), 'missing '+metric+' '+name)
            model, seed = row['model'], int(row['seed'])
            panel = data[row['track'],task,ctx][model]
            check(seed not in panel, 'repeated seed '+name)
            panel[seed] = (stats, rmse, frozen[name])
        check(not expected, f'missing score views for {name} {list(expected)[:3]}')
        check(run.digest(path) == read(root/'scored'/(name+'.json'))['score'],
              'score changed while analyzing '+name)
    return data



def gain(a, b):
    return 1-a/b if b > 0 else math.nan


def compare(data, reps=10000):
    comparisons, seed_table = [], []
    for (track, task, ctx), methods in sorted(data.items()):
        ablate = track == 'ablate'
        full = data['single', task, ctx]['QPE'] if ablate else methods['QPE']
        seeds = sorted(full)
        check(seeds == [13,29,47,71,101], f'wrong seeds {task}/{track}')
        names = sorted(m for m in methods if m != 'QPE')
        check(names and all(sorted(methods[m]) == seeds for m in names), 'unpaired '+task)
        arms = [full] + [methods[m] for m in names]
        errors = np.stack([np.stack([arm[s][1] for s in seeds]) for arm in arms])
        val = {m: float(np.mean([methods[m][s][2]['val'] for s in seeds])) for m in names}
        selected = None if ablate else min(names, key=lambda m: (val[m],m))
        key = track,task,'main','main',ctx
        stats = report.paired(errors, reps, report._panel_seed(key))
        oracle = None if ablate else min(names, key=lambda m: (stats[names.index(m)]['rival_rmse'],m))
        for method, score in zip(names, stats):
            rival = methods[method]
            labels = dict(track=track,task=task,context=ctx,rival=method,
                          validation_winner=method==selected,test_minimum=method==oracle)
            out = dict(**labels,**score)
            if ablate:
                # Apply the same leave-one-seed check in both directions.
                seed_diffs = np.array([rival[s][0]['rmse']-full[s][0]['rmse'] for s in seeds])
                out['stable_direction'] = bool(np.all(
                    (seed_diffs.sum()-seed_diffs)*np.sign(score['gain'])>0))
                out['mechanism'] = VARIANTS[method]
            comparisons.append(out)
            for seed in seeds:
                item = dict(**labels,seed=seed)
                for who, series in (('qpe',full),('rival',rival)):
                    metrics, _, info = series[seed]
                    keys = ('rmse','deep','mean_bias','worst_decile','seconds',
                            'channel0','channel1','channel2','channel3')
                    for k in keys:
                        item[who+'_'+k] = metrics.get(k)
                    for k in ('params','steps','updates','shared_step','best_step','val'):
                        item[who+'_'+k] = info.get(k)
                    item[who+'_train_s'] = info['seconds']
                    item[who+'_score_step'] = info.get('shared_step',info['best_step'])
                item['gain'] = gain(item['qpe_rmse'],item['rival_rmse'])
                seed_table.append(item)
            if task in CHANNELS:
                for k in ('deep','mean_bias','worst_decile',
                          *(f'channel{i}' for i in range(CHANNELS[task]))):
                    m, b = [float(np.mean([arm[s][0][k] for s in seeds])) for arm in (full,rival)]
                    out['qpe_'+k], out['rival_'+k], out[k+'_gain'] = m,b,gain(m,b)

    primary = [r for r in comparisons if r['track']=='single' and r['task'] in report.PUBLIC
               and r['validation_winner']]
    if len(primary)==len(report.PUBLIC):
        for row, p in zip(primary, report.holm([r['p'] for r in primary])):
            row['holm_public'] = p
    # Secondary family of tests. QPE minus ablation can be interpreted only
    # when the affected module is enabled in that task. NoGain changes
    # calibration/head training, not the fixed main-panel sensing strategy.
    tests = [r for r in comparisons if r['track']=='ablate'
             and (r['rival']!='NoGain' or r['task'] in SENSORS)]
    if tests:
        for row, p in zip(tests, report.holm([r['p'] for r in tests])):
            row['holm_ablation'] = p
    for row in comparisons:
        if row['track'] == 'ablate':
            row['evidence'] = label(row)
    return comparisons, seed_table


def label(row):
    if row['rival']=='NoGain' and row['task'] not in SENSORS:
        return 'inactive'
    if (not row['holm_ablation'] <= .05 or not row['stable_direction']
            or not np.isfinite(row['gain'])):
        return 'inconclusive'
    if row['lo95'] > 0 and row['winning_seeds'] >= 4:
        return 'retain_candidate'
    if row['hi95'] < 0 and row['winning_seeds'] <= 1:
        return 'simplify_candidate'
    return 'inconclusive'


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def overview(comparisons, info):
    lines = ['# Atlas frozen results', '',
             'Only the original Atlas main stratum is summarized here. The '
             'fieldcv development panels use different masks and validation objects.',
             'Validation winners are selected before comparing test RMSE. '
             'Test minima are descriptive. Positive gains favor QPE. The six '
             'public main comparisons use Holm correction. Lake is retrospective.', '',
             '|Task|Validation winner|QPE|Rival|Gain|95% interval|Seeds won|Holm p|Test minimum|',
             '|---|---|---:|---:|---:|---:|---:|---:|---|']
    single = [r for r in comparisons if r['track']=='single']
    minima = {r['task']:r for r in single if r['test_minimum']}
    for r in single:
        if r['validation_winner']:
            best = minima[r['task']]
            p = format(r['holm_public'],'.3g') if 'holm_public' in r else 'n/a'
            lines.append(f"|{r['task']}|{r['rival']}|{r['qpe']:.5g}|{r['rival_rmse']:.5g}|"
                         f"{r['gain']:+.2%}|{r['lo95']:+.2%} to {r['hi95']:+.2%}|"
                         f"{r['winning_seeds']}/{r['seeds']}|{p}|{best['rival']} ({best['gain']:+.2%})|")
    lines.extend(['','## HX and LDC', '',
                  'Both tasks withhold the center throughout development. '
                  'HX uses 40 peripheral labels and scores 627 central nodes. '
                  'LDC uses 42 and 841. The deepest quartile is measured from the wall '
                  'in HX and from the moving lid in LDC. Deep and channel effects '
                  'are descriptive. Exposure uses common training-step checkpoints. '
                  'The validation selection scores for this track are from best '
                  'validation checkpoints, which may differ from the scored checkpoints.',
                  'LDC has neither direct ablations nor an exposure track.', '',
                  '|Task|Track|Context|Rival|Gain|Deep gain|Worst channel gain|',
                  '|---|---|---:|---|---:|---:|---:|'])
    for r in comparisons:
        task = r['task']
        if task in CHANNELS and r['validation_winner']:
            gains = [r[f'channel{i}_gain'] for i in range(CHANNELS[task])]
            idx = int(np.argmin(gains))
            lines.append(f"|{task}|{r['track']}|{r['context']}|{r['rival']}|"
                         f"{r['gain']:+.2%}|{r['deep_gain']:+.2%}|{idx} ({gains[idx]:+.2%})|")
    lines.extend(['','## Mechanism evidence', '',
                  'A candidate requires the paired interval to exclude zero, Holm p at most '
                  '0.05 across applicable ablations and at least four of five seeds '
                  'in the same direction, also stable to dropping any one seed. These labels suggest a new '
                  'independent study. Training time caps can yield different update counts. '
                  'Compare the scoring steps and timings in paired_seeds.csv. NoGain is '
                  'inactive for sensor-free tasks. Its other main scores assess training '
                  'effects only. Active acquisition quality needs the separate sensing panels.',
                  '', '|Task|Ablation|QPE gain|95% interval|Holm p|Evidence|',
                  '|---|---|---:|---:|---:|---|'])
    for r in comparisons:
        if r['track']=='ablate':
            p = format(r['holm_ablation'],'.3g') if 'holm_ablation' in r else 'n/a'
            lines.append(f"|{r['task']}|{r['rival']}|{r['gain']:+.2%}|"
                         f"{r['lo95']:+.2%} to {r['hi95']:+.2%}|{p}|{r['evidence']}|")
    lines.extend(['', '## Provenance', '',
                  f"Migration log present = {info['migration_log']}. "
                  f"Import ledger present = {info['imports_log']}. "
                  f"Retained failure logs = {len(info['failure_logs'])}. "
                  'Review any migrations, hardware and concurrency before claiming '
                  'equal compute. The export audit checks file receipts and coverage. '
                  'It cannot establish the runtime independently.'])
    return '\n'.join(lines)+'\n'


def generate(root, dest):
    rows = run.manifest()
    check(not dest.exists(), 'choose a new report directory')
    info, frozen = verify(root, rows)
    data = load_panels(root, rows, frozen)
    comparisons, seeds = compare(data)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        result = Path(tmp)/'review'
        result.mkdir()
        write_csv(result/'contrasts.csv',comparisons)
        write_csv(result/'paired_seeds.csv',seeds)
        (result/'review.md').write_text(overview(comparisons, info), encoding='utf8')
        (result/'audit.json').write_text(json.dumps(info,indent=2),encoding='utf8')
        result.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--audit-only',action='store_true',help='filename coverage only, never opens scores')
    mode.add_argument('--out',type=Path,help='new output directory')
    a = p.parse_args()
    root = a.run.parent if a.run.name=='scores' else a.run
    if a.audit_only:
        status = inventory(root, run.manifest())
        print(json.dumps(status,indent=2))
        return 0 if status['files_present'] else 1
    generate(root, a.out)
    print(a.out/'review.md')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
