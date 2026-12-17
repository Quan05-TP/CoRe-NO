"""Single-thread development controls on paired, unmeasured spatial blocks."""
from .study import argparse, error, hashlib, json, np, Path, time
from .anchor_panel import panel
from .space_run import mask_sites
from .block_legacy import controls, pins as legacy_pins, ARMS as BASE

RULES = ('none','offset','short','long')
ARMS = tuple(b+'_'+r for b in BASE for r in RULES)


def pins():
    return dict(legacy_pins(), **{k:hashlib.sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                                  for k in ('anchor_controls','anchor_panel')})


def anchored(s,z,sites):
    """Independent kernel estimators with a shared local residual correction."""
    t = time.perf_counter()
    z = dict(z)
    aq, ay = z.pop('aq'), z.pop('ay')
    if aq.shape[1]!=1 or 'y' in z:
        raise ValueError('only one anchor allowed')
    gap = np.linalg.norm(z['q']-aq,axis=-1,keepdims=True)
    z['q'] = np.concatenate((z['q'],aq),1)
    z['w'] = np.concatenate((z['w'],np.ones((len(ay),1))),1)
    scales = [0.,1.,np.exp(-gap/.16),np.exp(-gap/.64)]
    setup = time.perf_counter()-t
    for b, pred, elapsed in controls(s,z,sites):
        t = time.perf_counter()
        delta = ay-pred[:,-1:]
        fields = [pred[:,:-1]+r*delta for r in scales]
        total = elapsed+setup+(time.perf_counter()-t)
        for rule, field in zip(RULES, fields):
            yield b+'_'+rule, field, total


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
    plan = dict(code=pins(), primary='adaptive_short', arms=ARMS, tasks=a.tasks,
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
                            s, z, y, sd, g, meta = panel(
                                task, a.root, a.po_root, seed, n, design=design, width=width)
                            for sites in ([0, 16] if task == 'AR' else [0]):
                                # mask_sites modifies sy. Each panel starts from the
                                # untouched bank, especially K16 after K0.
                                ref = dict(s, sy=s['sy'].copy())
                                query = dict(z, sy=z['sy'].copy())
                                mask_sites(ref, query, sites)
                                scores = {}
                                for name, est, elapsed in anchored(ref, query, sites):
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
