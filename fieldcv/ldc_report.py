"""Rebuild the tables for a completed, paired LDC development audit."""
from .ldc_confirm import (np, Path, argparse, json, digest, SEEDS, LAYOUTS, LEGACY_ARMS,
                          ARMS, LEGACY, START, STOP, PRIMARY, pins, dataset, paths)
import csv


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        w.writeheader()
        w.writerows(rows)


def bootstrap(losses):
    """Crossed bootstrap, shared count draws across all methods in a layout."""
    rng = np.random.default_rng(607)
    s, n = losses.shape[1:]
    draws = []
    for i in range(10):
        a = rng.multinomial(s, np.full(s, 1./s), size=1000)/s
        b = rng.multinomial(n, np.full(n, 1./n), size=1000)/n
        draws.append(np.einsum('mij,ij->mi', a @ losses, b))
    return np.concatenate(draws, axis=1)


def report(out, root):
    plan = json.loads((out/'plan.json').read_text())
    assert pins() == plan["pins"] and plan['hashes'] == [digest(p) for p in paths(root, 'LDC')]
    assert (out/'complete').read_text() == digest(out/'rows.jsonl')
    assert plan['primary'] == PRIMARY and plan['seeds'] == list(SEEDS)
    ids = json.loads((out/'groups.json').read_text())
    rows = [json.loads(line) for line in (out/'rows.jsonl').read_text().splitlines()]
    assert len(rows) == len(SEEDS)*len(LAYOUTS)*(len(ARMS)+len(LEGACY_ARMS))
    scores, cases, halves, powers = [], [], [], []
    losses = {}
    for layout in LAYOUTS:
        def select(m):
            z = [r for r in rows if r['layout'] == layout and r['model'] == m]
            if [r['seed'] for r in z] != list(SEEDS):
                raise ValueError('missing or repeated seed')
            return z
        main = select(PRIMARY)
        for r in main:
            powers.append({k: r[k] for k in ('layout','seed','axis','upper','support_sites',
                                              'query_sites','one_sided','power')})
        for legacy in (False, True):
            methods = [PRIMARY] + (list(LEGACY_ARMS) if legacy else [m for m in ARMS if m != PRIMARY])
            count = LEGACY if legacy else STOP-START
            l = np.array([[r['groups'][:count] for r in select(m)] for m in methods])
            if l.shape != (len(methods), len(SEEDS), count):
                raise ValueError('incomplete group data')
            boot = bootstrap(l)
            for j, m in enumerate(methods):
                group = select(m)
                secs = np.array([r['seconds'] for r in group])
                if not legacy:
                    losses[layout, m] = l[j]
                lo, hi = np.percentile(100*(1.-boot[0]/boot[j]), [2.5,97.5])
                base = dict(layout=layout, model=m, objects=count,
                            rmse=l[j].mean(), gain_pct=100*(1-l[0].mean()/l[j].mean()),
                            lo=lo, hi=hi, seed_wins=(l[j].mean(1)>l[0].mean(1)).sum(),
                            group_wins=(l[j].mean(0)>l[0].mean(0)).sum())
                details = {}
                if not (legacy and not j):
                    for k in ("channels","template_mse","variation_mse"):
                        v = np.mean([r[k] for r in group], axis=0)
                        for i, a in enumerate(v):
                            details[k+str(i)] = a
                    details.update(median_s=np.median(secs),max_s=secs.max())
                else:
                    for k in ("channels","template_mse","variation_mse"):
                        for i in range(3):
                            details[k+str(i)] = ''
                    details.update(median_s='', max_s='')
                scores.append(dict(base, **details))
                if j:
                    # Worst paired object and panel even when aggregate is favorable.
                    diff = l[0]-l[j]
                    b = diff.mean(0).argmax()
                    s = diff.mean(1).argmax()
                    cases.append(dict(layout=layout, model=m, objects=count,
                                      worst_group=ids[b][:16], primary=l[0,:,b].mean(),
                                      control=l[j,:,b].mean(), seed=SEEDS[s],
                                      primary_panel=l[0,s].mean(), control_panel=l[j,s].mean()))
                if layout == 'half' and not legacy:
                    for k in range(4):
                        a = l[0,k::4].mean()
                        b = l[j,k::4].mean()
                        halves.append(dict(model=m, axis=k%2, target_upper=k//2,
                                          panels=len(l[0,k::4]), rmse=b, gain_pct=100*(1.-a/b)))
    write(out/'scores.csv', scores)
    write(out/'counterexamples.csv', cases)
    write(out/'half.csv', halves)
    write(out/'orders.csv', powers)
    # Descriptive diagnostics only. Rank adjacent non-overlapping terminal-value
    # pairs by the size of the memory feature, using no fitted field predictions.
    _, z, y, sd, _ = dataset(root)
    x = z['x'][:,:,2].astype(float)
    end = x[:,-1]
    delta = end - x[:, -1-int(round(x.shape[1]/6))]
    idx = np.argsort(end).reshape(-1, 2)
    a, b = idx[:,0], idx[:,1]
    gap = np.abs(end[a]-end[b])
    change = np.abs(delta[a]-delta[b])
    field = np.sqrt((((y[a]-y[b])/sd)**2).mean((1,2)))
    pairs = []
    for k in np.argsort(-change):
        record = dict(first=ids[a[k]][:16], second=ids[b[k]][:16],
                      gap=gap[k], lag_gap=change[k], field_gap=field[k])
        for m in ('end_stretch','lag_stretch','end_auto_pair',PRIMARY):
            record[m] = losses['full',m][:,idx[k]].mean()
        pairs.append(record)
    write(out/'pairs.csv', pairs)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    report(a.out, a.root)
