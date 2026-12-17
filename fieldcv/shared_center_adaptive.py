"""Post hoc stress test: apply the same driver and radial priors to adaptive KRR.

Restricted to the full, shared reference grid so PRESS uses all sites and a
fixed tensor product. No new target groups and no changes to the main model.
"""
from .shared_center_run import (np, Path, argparse, json, digest, perf_counter, pins,
                                SEEDS, TASKS, PRIMARY, BATCH, load, reference,
                                fit_reference, matrices, crossfit_extension,
                                fingerprint, scores, shared_center)
from .shared_center_report import validated, write, paired
from .kernel import system


MODES = {
    'inner_only': (False, True, False),
    'history_only': (True, False, False),
    'history_inner': (True, True, False),
    'history_inner_lift': (True, True, True),
}


def operator(s, z, history, inner, lift):
    if set(z) != {'x', 'xm', 'w', 'q', 'sx', 'sy'} or z['sy'].size or z['sx'].size:
        raise ValueError('no target labels')
    if not np.all(s['q'] == s['q'][0]) or not np.all(z['q'] == z['q'][0]):
        raise ValueError('expected a shared grid')
    q, r = s['q'][0].astype(float), z['q'][0].astype(float)
    radius = np.linalg.norm(q-.5, axis=1)
    target = np.linalg.norm(r-.5, axis=1)
    if np.min(radius) < 1.e-7:
        raise ValueError('singular radial coordinate')
    if lift:
        inv = np.broadcast_to(np.arange(len(q)), s['w'].shape)
        laws = shared_center.support_laws(s, q, inv, s['y'].astype(float).mean(0))
        power = laws['lift']
    else:
        power = np.zeros(s['y'].shape[-1])
    scale = (radius[:, None]/.25)**power
    undo = (target[:, None]/.25)**power
    v = dict(s, y=s['y'].astype(float)/scale)
    state = fit_reference(v, z, 0)
    if len(state['lo']) != 7:
        raise ValueError('legacy features changed')
    for key in ('lo', 'pr'):
        state[key] = state[key][[0, 2, 4, 5, 6]]
    if history:
        # Keep the constant fit and the two full-trace kernels. Use the two
        # remaining slots for terminal + lag linear and quadratic responses.
        x = shared_center.features(s, z, 'lag')
        n = len(s['x'])
        kernel = x @ x[:n].T
        for i, K in enumerate([kernel, kernel**2], 1):
            state['lo'][i], state['pr'][i] = system(K[:n], K[n:], .01)
    if inner:
        w = state['w'] * np.exp(-np.minimum((radius/.32)**6, 25.))
        state['w'] = w/w.sum(1, keepdims=True)
    P, V, _ = matrices(v, state, state['q'], True)
    Q, U, _ = matrices(v, state, z['q'], False)
    if P.shape[:2] != (12, 5):
        raise ValueError('changed calibration budget')
    if lift:
        # Calibrate in the original response units after undoing the lift.
        mu = s['y'].astype(float).mean((0, 1))
        sd = s['y'].astype(float).std((0, 1)).clip(1.e-7)
        P = ((P*state['sd']+state['mu'])*scale-mu)/sd
        Q = ((Q*state['sd']+state['mu'])*undo-mu)/sd
        truth = (s['y']-mu)/sd
    else:
        mu, sd, truth = state['mu'], state['sd'], state['truth']
    out = crossfit_extension(P, Q, V, U, None, truth, state['w'], 'adaptive')
    return out*sd+mu


def run(rows, root, out):
    out.mkdir(parents=True, exist_ok=False)
    code = dict(pins(), shared_center_adaptive=digest(Path(__file__)))
    spec = dict(layout='full', seeds=SEEDS, tasks=TASKS, modes=MODES, atoms=60, steps=320,
                batch=BATCH, pins=code, scope='post hoc control, reused development data',
                primary='frozen shared predictions from the paired run')
    (out/'plan.json').write_text(json.dumps(spec, indent=2))
    summary = []
    with (out/'rows.jsonl').open('x') as f:
        for task in TASKS:
            train, z, y, sd, g = load(root, task)
            results = {m: [] for m in [PRIMARY, 'adaptive60']+list(MODES)}
            for seed in SEEDS:
                s = reference(train, seed, 'full')
                tr = fingerprint(s['x'], s['q'], s['y'], z['x'], z['q'])
                for m in [PRIMARY, 'adaptive60']:
                    r = rows[task, 'full', m, seed]
                    if r['inputs'] != tr or r['order'] != fingerprint(g):
                        raise ValueError('changed inputs')
                    results[m].append(r)
                for m in np.random.default_rng(seed).permutation(list(MODES)):
                    start = perf_counter()
                    pred = np.concatenate([operator(s, {k: v[i:i+BATCH] for k, v in z.items()},
                                                    *MODES[m]) for i in range(0, len(g), BATCH)])
                    dt = perf_counter()-start
                    if not 0 < dt <= 60:
                        raise ValueError('time limit')
                    r = dict(task=task, layout='full', model=m, seed=seed, inputs=tr,
                             order=fingerprint(g), seconds=dt, **scores(pred, y, sd))
                    results[m].append(r)
                    f.write(json.dumps(r, allow_nan=False)+'\n')
                f.flush()
                print(task, seed, flush=True)
            losses = np.array([[r['groups'] for r in v] for v in results.values()])
            draws = paired(losses)
            for j, (m, v) in enumerate(results.items()):
                lo, hi = np.percentile(draws[j], [2.5, 97.5])
                channels = np.mean([r['channels'] for r in v], 0)
                summary.append(dict(task=task, model=m, rmse=losses[j].mean(),
                                    gain_pct=100*(1.-losses[0].mean()/losses[j].mean()),
                                    lo=lo, hi=hi, panel_wins=(losses[0].mean(1)<losses[j].mean(1)).sum(),
                                    median_s=np.median([r['seconds'] for r in v]),
                                    channels=json.dumps(channels.tolist())))
    if code != dict(pins(), shared_center_adaptive=digest(Path(__file__))):
        raise ValueError('sources changed')
    write(out/'scores.csv', summary)
    (out/'complete').write_text(digest(out/'rows.jsonl'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    records = validated(args.root, args.out)
    run(records, args.root, args.out/'adaptive_prior')
