"""Single-thread replay on previously inspected development views, never formal data."""
from .hxldc_center import (np, Path, hashlib, json, argparse, perf_counter, paths,
                           digest, center, panel, reference, pins as base_pins)
from . import cavity_core, hx_swirl, geometry_response as op, shared_center

TASKS = ('HX', 'LDC')
SEEDS = tuple(range(74101, 74117))
LAYOUTS = ('full', 'fixed', 'complement')
PRIMARY = 'geometry_response'
PIN = '49d8aed655ff32e9665b910398021cf7192bd1deee2ba3905ed493e16b6b08c6'
POINTS = dict(HX=627, LDC=841)
ABLAT = {
    PRIMARY: {},
    'ridge_same_prior': dict(pool=False),
    'endpoint': dict(memory=False),
    'no_gap': dict(geometry=False),
    'no_exchange': dict(exchange=False),
    'no_layer': dict(layer=False),
    'no_odd': dict(parity=False),
    'no_modes': dict(modes=False),
    'no_amplitude': dict(order=False),
    'no_shift': dict(shift=False),
    'no_harmonics': dict(angular=False),
    'no_quartic': dict(higher=False),
    'fixed_scale': dict(coverage=False),
    'simple': dict(simple=True, higher=False, coverage=False, angular=False),
}
EXTRA = ('selected_same_prior', 'linear_same_prior', 'previous_shared')
METHODS = tuple(ABLAT)+EXTRA+('specialist',)


def pins():
    extra = ('geometry_response_run', 'geometry_response', 'shared_center', 'cavity_core',
             'ldc_profile', 'hx_swirl', 'hx_deficit')
    return dict(base_pins(), **{k: digest(Path(__file__).with_name(k+'.py')) for k in extra})


def fingerprint(*values):
    h = hashlib.sha256()
    for x in values:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def dataset(root, task, start=0, stop=154):
    a, b, c = paths(root, task)
    with np.load(a, allow_pickle=False) as inp:
        x, q, y, g = (inp[k] for k in ('x', 'q', 'y', 'group'))
    if center(q).any() or len(set(g)) != len(x):
        raise ValueError('invalid support observations')
    with np.load(b, allow_pickle=False) as sparse, np.load(c, allow_pickle=False) as dense:
        group, features = dense['group'], dense['x']
        if (not np.array_equal(sparse['group'], group) or not np.array_equal(sparse['x'], features)
                or len(set(group)) != len(group) or set(g)&set(group)):
            raise ValueError('input alignment or exclusivity')
        order = sorted(range(len(group)), key=lambda i: hashlib.sha256(
            ('dense_v1|'+str(group[i])).encode()).digest())[start:stop]
        loc = dense['q']
        take = center(loc)
        if take.sum() != POINTS[task] or len(order) != stop-start:
            raise ValueError('unexpected center geometry or object count')
        z = panel(features[order], loc[take])
        labels = dense['y'][:, take][order].copy()
    return dict(panel(x, q), y=y), z, labels, y.std((0,1), dtype=float).clip(1.e-7), group[order]


def same_prior(s, z, select=True, linear=False):
    """Independent dual kernel regression, sharing every geometry/response prior.

    Ridge strength is chosen by leave-one-reference-out error separately by
    channel. All sites contribute to selection, but only measured entries enter
    each site regression. Nonmatching masks are grouped for computational reuse.
    """
    op.checked(s, z)
    q, inv = np.unique(s['q'].reshape(-1,2), axis=0, return_inverse=True)
    q = q.astype(float)
    inv = inv.reshape(s['w'].shape)
    n, _, c = s['y'].shape
    X, Z, info = op.memory_basis(s, z)
    if linear:
        # The constant and linear terms occur first in the half-vectorization.
        cols = slice(0, info['drivers']+1)
        X, Z = X[:, cols], Z[:, cols]
    lam = np.array([.00001, .0001, .001, .01, .1, 1.]) if select else np.array([.001])
    mask = np.zeros((n, len(q)), dtype=bool)
    y = np.zeros((n, len(q), c))
    mask[np.arange(n)[:,None], inv] = True
    y[np.arange(n)[:,None], inv] = s['y']
    if mask.sum(0).min() < 4:
        raise ValueError('missing site')
    mu = y.sum(0)/mask.sum(0)[:,None]
    laws = op.support_laws(s, q, inv, mu)
    radial = np.exp(-np.minimum((np.linalg.norm(q-.5, axis=1)/.32)**6,25.))
    loss = np.zeros((len(lam), c))
    coeff = np.zeros((len(lam), len(q), X.shape[1], c))
    for rows in np.unique(mask.T, axis=0):
        j = np.flatnonzero((mask == rows[:,None]).all(0))
        F = X[rows]
        Y = y[rows][:,j]
        H = F@F.T
        for k, l in enumerate(lam):
            invH = np.linalg.solve(H+l*np.eye(len(H)), np.eye(len(H)))
            alpha = np.einsum('ij,jlc->ilc', invH, Y)
            residual = alpha/np.diag(invH)[:,None,None]
            loss[k] += (radial[j,None]*np.square(residual).sum(0)).sum(0)
            coeff[k,j] = np.einsum('if,ijc->jfc', F, alpha)
    opt = loss.argmin(0)
    beta = np.stack([coeff[v, :, :, k] for k,v in enumerate(opt)], axis=2)
    fields = np.einsum('ni,sic->nsc', Z, beta, optimize=True)
    out, diag = op.spatial_fit(s, q, fields, mu, laws, z['q'][0].astype(float))
    return out, dict(info, **diag, ridge=lam[opt].tolist())


def specialist_supported(task, s, z):
    """Record missing native specialist comparisons instead of imputing wins."""
    if not (s['q']==s['q'][0]).all():
        return 'requires identical sites for every reference'
    if task == 'HX':
        geo = hx_swirl.gap(2.*z['q'][0].astype(float)-1.)
        u = 2.*s['q'][0].astype(float)-1.
        a = hx_swirl.frame(u[np.linalg.norm(u,axis=1)<.996], geo)
        if min((a[:,0]<geo['left']).sum(),(a[:,0]>geo['right']).sum()) < 5:
            return 'requires five bulk points on both sides'
    return None


def run_model(s, z, m, task):
    if m in ABLAT:
        return op.evaluate(s, z, **ABLAT[m])
    if m == 'selected_same_prior':
        return same_prior(s, z)
    if m == 'linear_same_prior':
        return same_prior(s, z, linear=True)
    if m == 'previous_shared':
        return shared_center.predict(s, z), {}
    if m != 'specialist':
        raise ValueError(m)
    if task == 'HX':
        return hx_swirl.predict(s, z, 'head')[0], dict(arm='head')
    return cavity_core.predict(s, z), dict(arm='cavity_core')


def score(pred, labels, sd):
    if pred.shape != labels.shape or not np.isfinite(pred).all():
        raise ValueError('invalid prediction')
    err = (pred-labels)/sd
    loss = np.sqrt(np.mean(err*err, axis=(1,2)))
    return dict(rmse=loss.mean(), groups=loss.tolist(),
                channels=np.sqrt((err*err).mean(1)).mean(0).tolist(),
                bias=err.mean((0,1)).tolist(), template_mse=(err.mean(0)**2).mean(0).tolist(),
                variation_mse=err.var(0).mean(0).tolist())


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    files = [p for t in TASKS for p in paths(root, t)]
    plan = dict(primary=PRIMARY, conditions='full exterior vs native specialist and same-prior controls',
                tasks=TASKS, seeds=SEEDS, panels=LAYOUTS, ablations=ABLAT,
                methods=METHODS, supports=16, sensors=0, single_thread=True, cap_seconds=60,
                sample='first 154 validation groups in SHA256(dense_v1|group) order, reused',
                points=POINTS, metric='train-SD standardized RMSE per object and equal panel mean',
                subsets=[[0,16],[16,96],[96,154]], bootstrap=10000,
                status='exploratory only, thresholds and priors informed by earlier development data',
                pins=pins(), hashes=[digest(p) for p in files])
    if plan['pins']['geometry_response'] != PIN:
        raise ValueError('changed prediction rule')
    (out/'plan.json').write_text(json.dumps(plan, indent=2))
    data = {t: dataset(root, t) for t in TASKS}
    with (out/'rows.jsonl').open('x') as f:
        for seed in SEEDS:
            start = perf_counter()
            for task in TASKS:
                train, z, truth, sd, g = data[task]
                for layout in LAYOUTS:
                    s = reference(train, seed, layout)
                    if len(s['x']) != 16 or center(s['q']).any() or not center(z['q']).all():
                        raise ValueError('changed support')
                    op.checked(s, z)
                    meta = dict(task=task, layout=layout, seed=seed, order=fingerprint(g),
                                sites=s['y'].shape[1], spatial=fingerprint(np.unique(
                                    s['q'].reshape(-1,2), axis=0)),
                                inputs=fingerprint(s['x'], s['q'], s['y'], z['x'], z['q']))
                    rng = np.random.default_rng([seed, TASKS.index(task), LAYOUTS.index(layout)])
                    for m in rng.permutation(METHODS).tolist():
                        reason = specialist_supported(task, s, z) if m=='specialist' else None
                        if reason is not None:
                            row = dict(meta, model=m, unsupported=reason)
                        else:
                            t = perf_counter()
                            pred, diag = run_model(s, z, m, task)
                            dt = perf_counter()-t
                            if not 0 < dt <= plan['cap_seconds']:
                                raise ValueError('budget exceeded')
                            row = dict(meta, model=m, seconds=dt, diag=diag, **score(pred, truth, sd))
                        f.write(json.dumps(row, allow_nan=False)+'\n')
                    f.flush()
            print(seed, round(perf_counter()-start, 2), flush=True)
    if pins() != plan['pins'] or [digest(p) for p in files] != plan['hashes']:
        raise ValueError('modified study')
    (out/'complete').write_text(digest(out/'rows.jsonl'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    opts = p.parse_args()
    run(opts.root, opts.out)
