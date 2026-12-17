"""Single-thread paired replay on the two previously examined development grids."""
from .hxldc_center import (np, Path, hashlib, argparse, json, perf_counter, paths, digest,
                           center, reference, load, fit_reference, matrices, local_ridge,
                           crossfit_extension, pins as base_pins)
from . import hx_deficit, cavity_core, shared_center

SEEDS = tuple(range(53101, 53113))
TASKS = ('HX', 'LDC')
LAYOUTS = ('full', 'fixed', 'complement')
PRIMARY = 'shared'
# All entries below are the same across the two tasks.
ARMS = {
    PRIMARY: {},
    'stretch': dict(temporal='endpoint', geometry='off', order='off', inner=False),
    'history_stretch': dict(geometry='off', order='off', inner=False),
    'endpoint': dict(temporal='endpoint'),
    'time_band': dict(temporal='band'),
    'exponential_memory': dict(temporal='memory'),
    'spatial_high': dict(geometry='high'),
    'no_geometry': dict(geometry='off', order='off'),
    'stretch_lift': dict(geometry='off'),
    'no_lift': dict(order='off'),
    'amplitude_only': dict(order='amplitude'),
    'radius_only': dict(order='radial'),
    'no_inner_weight': dict(inner=False),
    'no_odd_parity': dict(geometry='unsigned'),
    'point': dict(geometry='point'),
}
CONTROLS = ('adaptive60', 'adaptive')
PIN = '294410fccfc78cd0adca74a614b809047182cfc9fe9acb07764aa2abe4b075c7'
BATCH = 32


def pins():
    extra = ('shared_center', 'shared_center_run', 'hx_deficit', 'cavity_core', 'ldc_profile')
    return dict(base_pins(), **{k: digest(Path(__file__).with_name(k+'.py')) for k in extra})


def controls(task, layout):
    if task == 'HX':
        return CONTROLS + ('no_mode',)
    return CONTROLS + (('cavity_core',) if layout != 'complement' else ())


def fingerprint(*values):
    h = hashlib.sha256()
    for x in values:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def adaptive(s, z, matched):
    """Legacy adaptive kernel and a separately fitted 12 x 5 variant."""
    st = fit_reference(s, z, 0)
    if matched:
        if len(st['lo']) != 7:
            raise ValueError('required all historical driver kernels')
        for k in ('lo', 'pr'):
            st[k] = st[k][[0, 2, 4, 5, 6]]
    P, V, pooled = matrices(s, st, st['q'], True)
    del pooled
    Q, U, pooled = matrices(s, st, z['q'], False)
    del pooled
    extra = None if matched else local_ridge(s, z, st, 0)
    count = len(P)*P.shape[1] + (0 if extra is None else len(extra[0]))
    if matched and count != 60:
        raise ValueError('unmatched kernel count')
    raw = crossfit_extension(P, Q, V, U, extra, st['truth'], st['w'], 'adaptive')
    return raw*st['sd']+st['mu'], dict(atoms=count, steps=320)


def run_model(s, z, arm):
    if 'y' in z or z['sy'].size or z['sx'].size or not np.all(z['q'] == z['q'][0]):
        raise ValueError('expected unlabeled target panel')
    if arm in ARMS:
        out, info = shared_center.evaluate(s, z, **ARMS[arm])
        return out, dict(info, atoms=60, steps=320)
    if arm in CONTROLS:
        # Limit memory for the legacy materialized candidate arrays. Each
        # batch includes its own complete fit. Charge the full elapsed time.
        panels = []
        for i in range(0, len(z['q']), BATCH):
            chunk = {k: v[i:i+BATCH] for k, v in z.items()}
            out, info = adaptive(s, chunk, arm == 'adaptive60')
            panels.append(out)
        return np.concatenate(panels), info
    if arm == 'no_mode':
        out, _ = hx_deficit.predict(s, z, 'annulus', mode=False)
        return out, dict(atoms=60, steps=320, pressure_distinct=2)
    if arm == 'cavity_core':
        return cavity_core.predict(s, z), dict(atoms=None, steps=None)
    raise ValueError(arm)


def scores(pred, y, sd):
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError('shape or nonfinite predictions')
    e = (pred-y)/sd
    loss = np.sqrt((e*e).mean((1, 2)))
    return dict(rmse=float(loss.mean()), groups=loss.tolist(),
                channels=np.sqrt((e*e).mean(1)).mean(0).tolist(),
                template_mse=np.square(e.mean(0)).mean(0).tolist(),
                response_mse=e.var(0).mean(0).tolist(), bias=e.mean((0, 1)).tolist())


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    files = [p for task in TASKS for p in paths(root, task)]
    plan = dict(primary=PRIMARY, controls=CONTROLS, seeds=SEEDS, tasks=TASKS, layouts=LAYOUTS,
                hypotheses='full center, versus adaptive, adaptive60 and stretch on both tasks',
                extras='HX no_mode on all, LDC cavity_core on shared reference grids',
                arms=ARMS, references=16, sensors=0, objects=96, threads=1,
                sample='first 96 SHA256(dense_v1|group), reused development objects',
                points={'HX': 627, 'LDC': 841}, metric='train-scaled equal object RMSE',
                budget='320 simplex steps per fit, legacy memory batches charged in full',
                batch_legacy=BATCH, cap_seconds=60, bootstrap=10000,
                pins=pins(), hashes=[digest(p) for p in files])
    if plan['pins']['shared_center'] != PIN:
        raise ValueError('frozen prediction source changed')
    (out/'plan.json').write_text(json.dumps(plan, indent=2))
    panels = {task: load(root, task) for task in TASKS}
    with (out/'rows.jsonl').open('x') as f:
        for i, seed in enumerate(SEEDS):
            for task in TASKS:
                train, z, y, sd, g = panels[task]
                if len(set(g)) != 96 or not center(z['q']).all() or y.shape[1] != plan['points'][task]:
                    raise ValueError('development panel changed')
                for layout in LAYOUTS:
                    t0 = perf_counter()
                    s = reference(train, seed, layout)
                    if len(s['x']) != 16 or center(s['q']).any():
                        raise ValueError('reference changed')
                    meta = dict(task=task, layout=layout, seed=seed, sites=s['q'].shape[1],
                                order=fingerprint(g), inputs=fingerprint(
                                    s['x'], s['q'], s['y'], z['x'], z['q']))
                    rng = np.random.default_rng([seed, TASKS.index(task), LAYOUTS.index(layout)])
                    models = tuple(ARMS) + controls(task, layout)
                    scores_by_arm = {}
                    for arm in rng.permutation(models).tolist():
                        start = perf_counter()
                        pred, diag = run_model(s, z, arm)
                        dt = perf_counter()-start
                        if not (0. < dt <= plan['cap_seconds']):
                            raise ValueError((arm, dt, 'time budget'))
                        row = dict(meta, model=arm, seconds=dt, diag=diag, **scores(pred, y, sd))
                        scores_by_arm[arm] = row['rmse']
                        f.write(json.dumps(row, allow_nan=False)+'\n')
                    f.flush()
                    print(seed, task, layout, round(perf_counter()-t0, 2), flush=True)
    if plan['pins'] != pins() or plan['hashes'] != [digest(p) for p in files]:
        raise ValueError('sources changed')
    (out/'complete').write_text(digest(out/'rows.jsonl'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.out)
