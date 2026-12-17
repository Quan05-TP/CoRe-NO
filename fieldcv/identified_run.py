"""Single-thread development model on paired, unmeasured spatial blocks."""
from .study import argparse, error, hashlib, json, np, Path, time
from .block_data import load_block
from .space_run import mask_sites
from .identified import evaluate
from .anchor_panel import panel
ARMS=('kernel','contrast','response')
ANCHORED=tuple(m+'_'+k for m in ('kernel','response') for k in
               ('none','offset','stationary','diagonal','modes','hybrid','bounded','calibrated'))


def pins():
    return {k: hashlib.sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
            for k in ('identified_run','identified','conditional','anchor_panel','response_prior','block_legacy', 'driver_basis', 'block_data', 'spatial_data', 'data', 'study',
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
    p.add_argument('--anchored',action='store_true')
    a = p.parse_args()
    if min(a.counts) < 3 or min(a.seeds) < 0 or not 0 < a.cap < np.inf:
        p.error('invalid reference count, seed or time cap')
    for values in (a.tasks, a.seeds, a.counts, a.widths, a.designs):
        if len(set(values)) != len(values):
            p.error('duplicate schedule values')
    arms=ANCHORED if a.anchored else ARMS
    loader=panel if a.anchored else load_block
    plan = dict(code=pins(), primary='response_bounded' if a.anchored else 'response',
                arms=arms, anchored=a.anchored,tasks=a.tasks,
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
                            s, z, y, sd, g, meta = loader(
                                task, a.root, a.po_root, seed, n, design=design, width=width)
                            for sites in ([0, 16] if task == 'AR' else [0]):
                                # mask_sites modifies sy. Each panel starts from the
                                # untouched bank, especially K16 after K0.
                                ref = dict(s, sy=s['sy'].copy())
                                query = dict(z, sy=z['sy'].copy())
                                mask_sites(ref, query, sites)
                                scores = {}
                                for name, est, info in evaluate(ref, query, sites, a.anchored):
                                    elapsed=info['seconds']
                                    if est.shape != y.shape:
                                        raise ValueError('prediction shape differs from targets')
                                    avg, grp = error(est, y, z['w'], sd, g)
                                    row = dict(task=task, seed=seed, n=n, width=width,
                                               design=design, sites=sites, arm=name, rmse=avg,
                                               groups=grp, metadata=meta, **info,
                                               within_cap=elapsed <= a.cap)
                                    f.write(json.dumps(row, allow_nan=False)+'\n')
                                    scores[name] = f'{avg:.6g}/{elapsed:.3f}'
                                if tuple(scores) != arms:
                                    raise ValueError('incomplete panel')
                                f.flush()
                                print(task, seed, n, width, design, sites, *scores.values(),
                                      flush=True)
    if plan['code'] != pins():
        raise ValueError('study code changed')
    (a.out/'complete').write_text('ok', encoding='utf8')


if __name__ == '__main__':
    main()
