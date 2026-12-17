"""Reconstruct paired development scores and optional equal-batch timing."""
import csv
from .shared_center_run import (np, Path, hashlib, json, argparse, perf_counter, digest,
                                paths, pins, load, run_model, scores, reference,
                                TASKS, LAYOUTS, PRIMARY, ARMS, CONTROLS, SEEDS, controls,
                                fingerprint, PIN)


def write(path, rows):
    with path.open("x", newline="", encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        w.writeheader()
        w.writerows(rows)


def validated(root, d):
    plan = json.loads((d/'plan.json').read_text())
    if plan['pins'] != pins() or plan['pins']['shared_center'] != PIN:
        raise ValueError('source mismatch')
    files = [p for task in TASKS for p in paths(root, task)]
    if [digest(p) for p in files] != plan['hashes']:
        raise ValueError('data changed')
    if digest(d/'rows.jsonl') != (d/'complete').read_text():
        raise ValueError('incomplete run')
    if plan['primary'] != PRIMARY or list(SEEDS) != plan['seeds'] or plan['arms'] != ARMS:
        raise ValueError('unexpected experiment')
    rows = [json.loads(r) for r in (d/'rows.jsonl').read_text().splitlines()]
    by_key = {(r['task'], r['layout'], r['model'], r['seed']): r for r in rows}
    expected = {(t, l, m, s) for t in TASKS for l in LAYOUTS for s in SEEDS
                for m in tuple(ARMS)+controls(t, l)}
    if len(rows) != len(by_key) or set(by_key) != expected:
        raise ValueError('duplicate, missing or unplanned panel')
    for (t, l, m, s), r in by_key.items():
        first = by_key[t, l, PRIMARY, s]
        if any(r[k] != first[k] for k in ('inputs', 'order', 'sites')):
            raise ValueError('unpaired data')
        if len(r['groups']) != 96 or abs(np.mean(r['groups'])-r['rmse']) > 1.e-10:
            raise ValueError('wrong object count or aggregation')
        if not (0. < r['seconds'] <= plan['cap_seconds']):
            raise ValueError('timing')
        if m in tuple(ARMS)+('adaptive60',):
            if r['diag']['steps'] != 320 or r['diag']['atoms'] != 60:
                raise ValueError('wrong optimization budget')
    return by_key


def paired(losses):
    rng = np.random.default_rng(579)
    m, s, n = losses.shape
    by_panel = rng.multinomial(s, np.ones(s)/s, 10000)/s
    by_object = rng.multinomial(n, np.ones(n)/n, 10000)/n
    samples = []
    for i in range(m):
        samples.append((by_panel @ losses[i] * by_object).sum(1))
    return 100*(1.-samples[0] / np.stack(samples))


def summary(index, out):
    comparison, channels, selection, cases = [], [], [], []
    for task in TASKS:
        for layout in LAYOUTS:
            methods = tuple(ARMS)+controls(task, layout)
            if methods[0] != PRIMARY:
                raise ValueError('primary must be first')
            groups = [[index[task, layout, m, seed] for seed in SEEDS] for m in methods]
            losses = np.array([[r['groups'] for r in rows] for rows in groups])
            samples = paired(losses)
            active = groups[0]
            main = np.mean([r['channels'] for r in active], 0)
            for r in active:
                d = r['diag']
                for i, family in enumerate(d['families']):
                    selection.append(dict(task=task, layout=layout, seed=r['seed'], channel=i+1,
                                          drivers=d['driver_features'], axis=d['axis'],
                                          power=int(d['power'][i]), linear=int(d['linear'][i]),
                                          slope=d['slope'][i], radial_r2=d['radial_r2'][i],
                                          family=family, sign=d['sign'][i],
                                          driver_weight=d['driver_weight'][i]))
            for k, m in enumerate(methods):
                panel = groups[k]
                secs = np.array([r['seconds'] for r in panel])
                lo, hi = np.percentile(samples[k], [2.5, 97.5])
                p = losses[k].mean(1)
                g = losses[k].mean(0)
                a = losses[0].mean(1)
                b = losses[0].mean(0)
                common = dict(task=task, layout=layout, model=m)
                comparison.append(dict(common, rmse=p.mean(), gain_pct=100*(1.-a.mean()/p.mean()),
                                       lo=lo, hi=hi, panel_wins=(p>a).sum(), object_wins=(g>b).sum(),
                                       median_s=np.median(secs), max_s=secs.max(),
                                       atoms=panel[0]['diag']['atoms'], steps=panel[0]['diag']['steps']))
                if k:
                    i, j = (a-p).argmax(), (b-g).argmax()
                    cases.append(dict(common, seed=SEEDS[i], primary_panel=a[i], control_panel=p[i],
                                      object_index=j, primary_object=b[j], control_object=g[j]))
                v = {name: np.mean([r[name] for r in panel], 0)
                     for name in ('channels', 'bias', 'template_mse', 'response_mse')}
                for i, ch in enumerate(v['channels']):
                    channels.append(dict(common, channel=i+1, rmse=ch,
                                         gain_pct=100*(1.-main[i]/ch), bias=v['bias'][i],
                                         template_rms=np.sqrt(v['template_mse'][i]),
                                         response_rms=np.sqrt(v['response_mse'][i])))
    write(out/'scores.csv', comparison)
    write(out/'channels.csv', channels)
    write(out/'selection.csv', selection)
    write(out/'counterexamples.csv', cases)


def equal_batch(index, root, out):
    """The same first 16 query objects per fit. Recheck against recorded losses."""
    plan = dict(methods=[PRIMARY,'adaptive60','adaptive','stretch','history_stretch'],
                also='task-specific specialist where applicable', seeds=SEEDS[:3],
                queries=16, references=16, repeats=1, pins=pins(), threads=1,
                expected='compare per-object errors to the main run within 1e-6')
    (out/'timing_plan.json').open('x').write(json.dumps(plan, indent=2))
    rows = []
    for task in TASKS:
        train, z, y, sd, g = load(root, task)
        sub = {k: v[:16] for k, v in z.items()}
        for layout in LAYOUTS:
            models = plan['methods']+list(controls(task, layout)[len(CONTROLS):])
            for seed in plan['seeds']:
                s = reference(train, seed, layout)
                rng = np.random.default_rng([seed, TASKS.index(task), LAYOUTS.index(layout), 13])
                for m in rng.permutation(models):
                    r = index[task, layout, m, seed]
                    if r['inputs'] != fingerprint(s['x'], s['q'], s['y'], z['x'], z['q']):
                        raise ValueError('control data changed')
                    t = perf_counter()
                    pred, diag = run_model(s, sub, m)
                    dt = perf_counter()-t
                    groups = scores(pred, y[:16], sd)['groups']
                    err = np.max(np.abs(np.array(groups)-np.array(r['groups'][:16])))
                    if not (0. < dt <= 60 and err < 1.e-6):
                        raise ValueError((task, layout, seed, m, dt, err))
                    rows.append(dict(task=task, layout=layout, seed=seed, model=m,
                                     seconds=dt, max_abs_error_delta=err, atoms=diag['atoms']))
            print(task, layout, 'equal batch verified', flush=True)
    write(out/'timing.csv', rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--timing', action='store_true')
    args = p.parse_args()
    records = validated(args.root, args.out)
    if args.timing:
        equal_batch(records, args.root, args.out)
    else:
        summary(records, args.out)
