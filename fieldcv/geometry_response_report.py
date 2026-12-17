"""Checked development replay summaries with paired and stratified scores."""
import csv
from .geometry_response_run import (np, Path, json, hashlib, argparse, perf_counter,
                                     paths, digest, center, reference, pins, dataset,
                                     METHODS, PRIMARY, TASKS, LAYOUTS, SEEDS, POINTS,
                                     ABLAT, PIN, fingerprint, run_model, score, op,
                                     specialist_supported)


def write(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        w.writeheader()
        w.writerows(rows)


def checked(root, d):
    plan = json.loads((d/'plan.json').read_text())
    files = [p for t in TASKS for p in paths(root, t)]
    if (plan['pins'] != pins() or plan['pins']['geometry_response'] != PIN
            or plan['hashes'] != [digest(p) for p in files]
            or plan['primary'] != PRIMARY or plan['ablations'] != ABLAT
            or plan['seeds'] != list(SEEDS) or plan['methods'] != list(METHODS)
            or plan['points'] != POINTS):
        raise ValueError('changed inputs, method or panel definitions')
    if (d/'complete').read_text() != digest(d/'rows.jsonl'):
        raise ValueError('corrupt or incomplete')
    rows = [json.loads(line) for line in (d/'rows.jsonl').read_text().splitlines()]
    z = {(r['task'],r['layout'],r['model'],r['seed']): r for r in rows}
    expected = {(t,l,m,s) for t in TASKS for l in LAYOUTS for m in METHODS for s in SEEDS}
    if len(z) != len(rows) or set(z) != expected:
        raise ValueError('unexpected, missing or duplicate cells')
    for (t,l,m,s),r in z.items():
        ref = z[t,l,PRIMARY,s]
        if any(r[k] != ref[k] for k in ('inputs','order','sites','spatial')):
            raise ValueError('unpaired methods')
        if 'unsupported' in r:
            if m != 'specialist' or l == 'full':
                raise ValueError('unexpected unavailable method')
            continue
        if not 0 < r['seconds'] <= plan['cap_seconds'] or len(r['groups']) != 154:
            raise ValueError('time or panel size')
        if abs(r['rmse']-np.mean(r['groups'])) > 1.e-10:
            raise ValueError('inconsistent score')
        mse = np.mean(np.add(r['template_mse'],r['variation_mse']))
        if abs(mse - np.mean(np.square(r['groups']))) > 1.e-8:
            raise ValueError('inconsistent residual decomposition')
    return z


def paired(x, y, ci=True):
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError('wrong paired dimensions')
    ns, ng = x.shape
    out = dict(panels=ns, objects=ng, primary=x.mean(), control=y.mean(),
               gain_pct=100*(1.-x.mean()/y.mean()), lo='', hi='',
               panel_wins=(x.mean(1)<y.mean(1)).sum(), object_wins=(x.mean(0)<y.mean(0)).sum())
    if ci:
        rng = np.random.default_rng(1493)
        weights = rng.multinomial(ns,np.ones(ns)/ns,10000)
        obj = rng.multinomial(ng,np.ones(ng)/ng,10000)
        trial = 100.*(1.-((weights@x)*obj).sum(1)/((weights@y)*obj).sum(1))
        out['lo'], out['hi'] = np.percentile(trial,[2.5,97.5])
    return out


def summarize(index, out):
    rows, channels, masks, exceptions, raw, subsets, failures = [], [], [], [], [], [], []
    for task in TASKS:
        for layout in LAYOUTS:
            for seed in SEEDS:
                a = index[task, layout, PRIMARY, seed]
                d = a['diag']
                g = d['gap'] or {}
                link = next(iter(d['coupling'].values()),{})
                raw.append(dict(task=task,layout=layout,seed=seed,
                                mask=a['spatial'][:16], rmse=a['rmse'],
                                first_order=d['first_order'], quadratic=d['quadratic'],
                                odd=d['odd'], amplitude=d['amplitude'],
                                radial_weight=d['radial_weight'], dynamic=d['dynamic'],
                                contrast=g.get('contrast'), consistent=g.get('consistency'),
                                detected=g.get('axis'), rear=link.get('rear'),
                                rank=link.get('rank'), anticorrelation=link.get('anticorrelation')))
            for m in METHODS:
                panel = [index[task,layout,m,s] for s in SEEDS]
                for r in panel:
                    if 'unsupported' in r:
                        exceptions.append(dict(task=task, layout=layout, model=m,
                                               seed=r['seed'], reason=r['unsupported']))
                panel = [r for r in panel if 'unsupported' not in r]
                if not panel:
                    continue
                main = [index[task, layout, PRIMARY, r['seed']] for r in panel]
                x = np.array([r['groups'] for r in main])
                y = np.array([r['groups'] for r in panel])
                head = dict(task=task, layout=layout, model=m)
                dt = np.array([r['seconds'] for r in panel])
                rows.append(dict(head, **paired(x,y), median_s=np.median(dt), max_s=dt.max()))
                for lo, hi in ((0,16),(16,96),(96,154)):
                    subsets.append(dict(head, first=lo, stop=hi, **paired(x[:,lo:hi],y[:,lo:hi],False)))
                for mask in sorted(set(r['spatial'] for r in panel)):
                    selected = np.array([r['spatial']==mask for r in panel])
                    masks.append(dict(head, mask=mask[:16], **paired(x[selected],y[selected],False)))
                for j in range(len(panel[0]['channels'])):
                    r = {k: np.mean([v[k][j] for v in panel]) for k in
                         ('channels','bias','template_mse','variation_mse')}
                    baseline = np.mean([u['channels'][j] for u in main])
                    channels.append(dict(head, channel=j+1, primary=baseline, control=r['channels'],
                                         gain_pct=100*(1.-baseline/r['channels']), bias=r['bias'],
                                         template_rms=np.sqrt(r['template_mse']),
                                         variation_rms=np.sqrt(r['variation_mse'])))
                if m != PRIMARY:
                    i = (x.mean(0)-y.mean(0)).argmax()
                    j = (x.mean(1)-y.mean(1)).argmax()
                    failures.append(dict(head, object_index=i,primary_object=x[:,i].mean(),
                                         control_object=y[:,i].mean(), seed=panel[j]['seed'],
                                         primary_panel=x[j].mean(), control_panel=y[j].mean()))
    for name, entries in [('scores',rows),('channels',channels),('masks',masks),
                          ('unsupported',exceptions),('selection',raw),('subsets',subsets),
                          ('counterexamples',failures)]:
        write(out/(name+'.csv'),entries)


def timing(index, root, out):
    """Object batching invariance and an equal 16-object inference comparison."""
    rows = []
    for t in TASKS:
        train,z,y,sd,g = dataset(root,t)
        sub = {k:v[:16] for k,v in z.items()}
        for l in LAYOUTS:
            for seed in SEEDS[:4]:
                s = reference(train,seed,l)
                models = [PRIMARY,'ridge_same_prior','selected_same_prior','linear_same_prior',
                          'previous_shared','specialist']
                for m in np.random.default_rng(seed).permutation(models):
                    expected = index[t,l,m,seed]
                    if expected['inputs'] != fingerprint(s['x'],s['q'],s['y'],z['x'],z['q']):
                        raise ValueError('inputs changed')
                    if m == 'specialist':
                        reason = specialist_supported(t,s,z)
                        if reason != expected.get('unsupported'):
                            raise ValueError('specialist conditions changed')
                        if reason:
                            continue
                    t0 = perf_counter()
                    pred, info = run_model(s,sub,m,t)
                    dt = perf_counter()-t0
                    err = np.abs(np.subtract(score(pred,y[:16],sd)['groups'],
                                             expected['groups'][:16])).max()
                    if not (err < 1.e-6 and 0. < dt <= 60.):
                        raise ValueError((m,err,dt))
                    rows.append(dict(task=t,layout=l,seed=seed,model=m,seconds=dt,
                                     max_abs_error_delta=err))
        print(t,'batch audit complete',flush=True)
    write(out/'timing.csv',rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--timing',action='store_true')
    a = p.parse_args()
    index = checked(a.root, a.out)
    if a.timing:
        timing(index, a.root, a.out)
    else:
        summarize(index, a.out)
