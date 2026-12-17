"""Single-thread development controls on paired, unmeasured spatial blocks."""
from .study import argparse, error, hashlib, json, np, Path, time
from .block_data import load_block
from .space_run import mask_sites
from .continuation import (augmented, crossfit_extension, fit_reference,
                           local_ridge, matrices, optimize)
from . import split


ARMS = ('prior_stack320', 'global', 'channel', 'stack320', 'pooled320',
        'external320', 'object320', 'adaptive')


def object320(P, Q, V, U, extra, target, w):
    """The object320 control from space_controls, using the fitted bank."""
    A, B = augmented(P, V, 'joint'), augmented(Q, U, 'joint')
    if extra is not None:
        A = np.concatenate((A, extra[0]))
        B = np.concatenate((B, extra[1]))
    wt = w
    for i in range(4):
        coef = optimize(A[:, None], V, target, wt, 'stack', 80)
        if i < 3:
            err = target - np.einsum('knpc,kc->npc', A, coef)
            mse = (w * (err**2).mean(2)).sum(1, keepdims=True)
            wt = w / np.sqrt(mse + .05 * mse.mean() + 1.e-12)
    return np.einsum('knpc,kc->npc', B, coef)


def controls(s, z, sites):
    start = time.perf_counter()
    state = fit_reference(s, z, sites)
    P, V, pooled = matrices(s, state, state['q'], True)
    Q, U, pooled_q = matrices(s, state, z['q'], False)
    extra = local_ridge(s, z, state, sites)
    common = time.perf_counter() - start
    target, w = state['truth'], state['w']
    # As in space_controls, site exclusion is valid on identical unpadded
    # grids only. A common number of sites need not imply a common grid.
    for _, pred, info in split.evaluate(s, z, sites, ['stack320'],
                                        omit_site=state['aligned']):
        yield 'prior_stack320', pred, info['seconds']
    for arm in ARMS[1:]:
        t = time.perf_counter()
        if arm == 'object320':
            out = object320(P, Q, V, U, extra, target, w)
        elif arm in ('external320', 'adaptive'):
            out = crossfit_extension(P, Q, V, U, extra, target, w, arm)
        else:
            a, b = (pooled, pooled_q) if arm == 'pooled320' else (P, Q)
            steps = 0 if arm in ('global', 'channel') else 320
            coef = optimize(a, V, target, w, arm, steps)
            out = np.einsum('knpc,kc->npc', augmented(b, U, 'joint'), coef)
        pred = out * state['sd'] + state['mu']
        yield arm, pred, common + (time.perf_counter() - t)


def pins():
    return {k: hashlib.sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
            for k in ('block_legacy', 'block_data', 'spatial_data', 'data', 'study',
                      'space_run', 'observability', 'continuation', 'external',
                      'kernel', 'patches', 'split', 'space_controls')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root', 'po-root', 'out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--tasks', nargs='+', default=['HX', 'LDC', 'Lake', 'PO', 'AR'])
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--counts', nargs='+', type=int, default=[16])
    p.add_argument('--widths', nargs='+', type=float, choices=(.25, .5), default=[.25, .5])
    p.add_argument('--designs', nargs='+', choices=('fixed', 'complement'),
                   default=['fixed', 'complement'])
    p.add_argument('--cap', type=float, default=60.)
    a = p.parse_args()
    if min(a.counts) < 3 or min(a.seeds) < 0 or not 0 < a.cap < np.inf:
        p.error('invalid reference count, seed or time cap')
    for values in (a.tasks, a.seeds, a.counts, a.widths, a.designs):
        if len(set(values)) != len(values):
            p.error('duplicate schedule values')
    plan = dict(code=pins(), primary='adaptive', arms=ARMS, tasks=a.tasks,
                seeds=a.seeds, counts=a.counts, widths=a.widths,
                designs=a.designs, cap=a.cap, lake_widths=[.5])
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out/'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf8')
    with (a.out/'rows.jsonl').open('x', encoding='utf8') as f:
        for task in a.tasks:
            for seed in a.seeds:
                for n in a.counts:
                    for width in a.widths:
                        if task == 'Lake' and width != .5:
                            continue
                        for design in a.designs:
                            s, z, y, sd, g, meta = load_block(
                                task, a.root, a.po_root, seed, n, design=design, width=width)
                            for sites in ([0, 16] if task == 'AR' else [0]):
                                # mask_sites modifies sy. Each panel starts from the
                                # untouched bank, especially K16 after K0.
                                ref = dict(s, sy=s['sy'].copy())
                                query = dict(z, sy=z['sy'].copy())
                                mask_sites(ref, query, sites)
                                scores = {}
                                for name, est, elapsed in controls(ref, query, sites):
                                    if est.shape != y.shape:
                                        raise ValueError('prediction shape differs from targets')
                                    avg, grp = error(est, y, z['w'], sd, g)
                                    row = dict(task=task, seed=seed, n=n, width=width,
                                               design=design, sites=sites, arm=name, rmse=avg,
                                               groups=grp, metadata=meta, seconds=elapsed,
                                               within_cap=elapsed <= a.cap)
                                    f.write(json.dumps(row, allow_nan=False)+'\n')
                                    scores[name] = f'{avg:.6g}/{elapsed:.3f}'
                                if tuple(scores) != ARMS:
                                    raise ValueError('incomplete panel')
                                f.flush()
                                print(task, seed, n, width, design, sites, *scores.values(),
                                      flush=True)
    if plan['code'] != pins():
        raise ValueError('study code changed')
    (a.out/'complete').write_text('ok', encoding='utf8')


if __name__ == '__main__':
    main()
