"""One locked dense development audit. Only the LDC train/val and LDN val paths."""
from .hxldc_center import (np, Path, hashlib, json, argparse, perf_counter, paths, digest,
                           center, panel, reference, conventional, identified)
from .hxldc_challenge import half, pins as previous_pins
from .ldc_profile import predict, orders, one_sided, STEPS

SEEDS = tuple(range(41101, 41121))
LAYOUTS = ('full', 'fixed', 'complement', 'half')
START, STOP = 154, 790
LEGACY = 64
ARMS = {
    # Driver history, spatial bank, static split, inner-site weighting, order heuristic
    'end_stretch': (False, False, False, False, 'none'),
    'lag_stretch': (True, False, False, False, 'none'),
    'lag_stretch_inner': (True, False, False, True, 'none'),
    'lag_auto_smooth': (True, 'auto', False, True, 'smooth'),
    'end_auto_pair': (False, 'auto', False, True, 'pair'),
    'lag_auto_pair': (True, 'auto', False, True, 'pair'),
    'lag_auto_split': (True, 'auto', True, True, 'pair'),
    'lag_auto_uniform': (True, 'auto', False, False, 'pair'),
    'lag_profile_pair': (True, True, False, True, 'pair'),
    'lag_stretch_pair': (True, False, False, True, 'pair'),
    'lag_auto_fixed3': (True, 'auto', False, True, 'pilot'),
}
PRIMARY = 'lag_auto_pair'
LEGACY_ARMS = ('adaptive', 'response')


def pins():
    modules = ('ldc_profile', 'ldc_confirm')
    return dict(previous_pins(), **{m: digest(Path(__file__).with_name(m+'.py')) for m in modules})


def partition(group):
    rows = sorted(range(len(group)), key=lambda i: hashlib.sha256(
        ('dense_v1|'+str(group[i])).encode()).digest())
    if len(group) != STOP or len(set(group)) != STOP:
        raise ValueError("unexpected development groups")
    return rows[:START], rows[START:STOP]


def dataset(root):
    a, b, c = paths(root, 'LDC')
    with np.load(a, allow_pickle=False) as sparse:
        x, q, y, g = (sparse[k] for k in ('x', 'q', 'y', 'group'))
    if len(q) != 42 or center(q).any() or len(set(g)) != len(g) or len(g) != 3159:
        raise ValueError("unexpected training layout")
    with np.load(b, allow_pickle=False) as check, np.load(c, allow_pickle=False) as dense:
        vg, X = dense['group'], dense['x']
        if set(vg) & set(g) or not np.array_equal(vg, check['group']) or not np.array_equal(X, check['x']):
            raise ValueError("invalid validation groups")
        seen, rows = partition(vg)
        if len(set(vg[seen]) & set(vg[rows])):
            raise ValueError("reused group")
        loc = dense['q']
        take = center(loc)
        if take.sum() != 841:
            raise ValueError("unexpected dense center count")
        z = panel(X[rows], loc[take])
        labels = dense['y'][:, take][rows].copy()
    return dict(panel(x, q), y=y), z, labels, y.std((0, 1), dtype=float).clip(1.e-7), vg[rows]


def summarize(model, pred, seconds, truth, sd, meta):
    if pred.shape != truth.shape or not (0 < seconds <= 60):
        raise ValueError((model, pred.shape, truth.shape, seconds))
    delta = (pred-truth) / sd
    sq = delta**2
    loss = np.sqrt(sq.mean((1, 2)))
    return dict(meta, model=model, seconds=seconds, groups=loss.tolist(),
                rmse=loss.mean(), channels=np.sqrt(sq.mean(1)).mean(0).tolist(),
                template_mse=(delta.mean(0)**2).mean(0).tolist(),
                variation_mse=delta.var(0).mean(0).tolist())


def older(s, z):
    # The older procedures build a much larger tensor per query. Compare on
    # the prespecified first 64 new groups to keep a predictable memory bound.
    for m, pred, dt in conventional(s, z):
        if m == 'adaptive':
            yield m, pred, dt
    for m, pred, info in identified.evaluate(s, z, 0):
        if m == 'response':
            yield m, pred, info['seconds']


def run(root, out):
    out.mkdir(exist_ok=False, parents=True)
    inputs = paths(root, 'LDC')
    plan = dict(primary=PRIMARY, main='full', layouts=LAYOUTS, seeds=SEEDS, arms=ARMS,
                baseline='end_stretch', stronger='lag_stretch', hard_prior='lag_auto_fixed3',
                sensors=0, supports=16, sample=[START, STOP], axes=[(i%2, (i//2)%2) for i in range(len(SEEDS))],
                score='Mean object-level standardized RMSE. Positive gain means lower error.',
                partition='ascending SHA256(dense_v1|group), zero-based half open',
                steps=STEPS, candidates=60, cap_seconds=60, threads=1,
                legacy=dict(arms=LEGACY_ARMS, first=LEGACY, timed=False),
                uncertainty='10000 paired bootstrap draws by reference panel and object, seed 607',
                hashes=[digest(f) for f in inputs], pins=pins())
    (out/'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    train, query, labels, sd, g = dataset(root)
    gids = [hashlib.sha256(str(v).encode()).hexdigest() for v in g]
    (out/'groups.json').write_text(json.dumps(gids))
    with (out/'rows.jsonl').open('x') as f:
        for i, seed in enumerate(SEEDS):
            start = perf_counter()
            for layout in LAYOUTS:
                if layout == 'half':
                    axis, upper = plan['axes'][i]
                    s, z, take = half(train, query, seed, axis, upper, 'complement')
                    truth = labels[:, take]
                else:
                    axis, upper = None, None
                    s, z, truth = reference(train, seed, layout), query, labels
                if center(s['q']).any() or not center(z['q']).all() or z['sy'].size or 'y' in z:
                    raise ValueError("overlap or target leakage")
                _, inv = np.unique(s['q'].reshape(-1, 2), axis=0, return_inverse=True)
                power = orders(s, inv.reshape(s['w'].shape))
                meta = dict(seed=seed, layout=layout, axis=axis, upper=upper,
                            one_sided=one_sided(s['q']), power=power.tolist(),
                            support_sites=s['y'].shape[1], query_sites=truth.shape[1])
                rng = np.random.default_rng([seed, LAYOUTS.index(layout)])
                for m in rng.permutation(list(ARMS)):
                    t = perf_counter()
                    pred = predict(s, z, *ARMS[m])
                    dt = perf_counter()-t
                    row = summarize(m, pred, dt, truth, sd, meta)
                    f.write(json.dumps(row, allow_nan=False)+'\n')
                    del pred
                sub = {k: v[:LEGACY] for k, v in z.items()}
                for m, pred, dt in older(s, sub):
                    row = summarize(m, pred, dt, truth[:LEGACY], sd, meta)
                    f.write(json.dumps(row, allow_nan=False)+'\n')
                f.flush()
            print(seed, round(perf_counter()-start, 3), flush=True)
    if plan['pins'] != pins() or plan['hashes'] != [digest(f) for f in inputs]:
        raise ValueError("sources changed")
    (out/'complete').write_text(digest(out/'rows.jsonl'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.out)
