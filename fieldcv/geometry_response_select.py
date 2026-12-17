"""Post hoc support-only simplification on new reference seeds, reused development groups.

This file does not change the locked predictor and must not be reported as
part of its original comparison. The threshold was informed by prior pilots.
"""
from .geometry_response_run import (np, Path, argparse, json, perf_counter, digest, paths,
                                    pins, dataset, PRIMARY, TASKS, LAYOUTS, PIN, op, reference,
                                    same_prior, run_model, fingerprint, score)
from .geometry_response_report import paired, write

SEEDS = tuple(range(75201, 75217))
ARMS = ('choose', PRIMARY, 'ridge_same_prior', 'linear_same_prior', 'partial_pool')
THRESHOLD = .10


def support_score(s, z):
    """Relative PRESS error of the linear fit on support only.

    The design includes the same memory features as the nonlinear candidate.
    Measure residuals relative to between-reference variation at shared sites.
    """
    op.checked(s,z)
    X, _, info = op.memory_basis(s, z)
    q, inv = np.unique(s['q'].reshape(-1,2), axis=0, return_inverse=True)
    inv = inv.reshape(s['w'].shape)
    mask = np.zeros((len(X),len(q)),bool)
    y = np.zeros(mask.shape+(s['y'].shape[-1],))
    mask[np.arange(len(X))[:,None],inv] = True
    y[np.arange(len(X))[:,None],inv] = s['y']
    if mask.sum(0).min() < 4:
        raise ValueError('missing coverage')
    w = np.exp(-np.minimum((np.linalg.norm(q-.5,axis=1)/.32)**6,25))
    err = 0.
    scale = 0.
    for rows in np.unique(mask.T,axis=0):
        j = np.flatnonzero((mask==rows[:,None]).all(0))
        U = X[rows,:info['drivers']+1]
        K = U@U.T+.001*np.eye(len(U))
        B = np.linalg.solve(K,np.eye(len(U)))
        Z = y[rows][:,j]
        e = np.einsum('ij,jsc->isc',B,Z)/np.diag(B)[:,None,None]
        err += (e*e*w[j,None]).sum((0,1))
        scale += ((Z-Z.mean(0))**2*w[j,None]).sum((0,1))
    relative = np.sqrt(err/scale.clip(1.e-14))
    return float(np.median(relative[scale>1.e-14])) if np.any(scale>1.e-14) else 0.


def dispatch(s,z,linear=True):
    risk = support_score(s,z)
    q, counts = np.unique(s['q'].reshape(-1,2), axis=0, return_counts=True)
    sparse = counts.min() < len(s['q'])
    if linear and risk <= THRESHOLD:
        pred, _ = same_prior(s,z,linear=True)
        return pred, 'linear_same_prior', risk
    return op.evaluate(s,z,pool=sparse)[0], (PRIMARY if sparse else 'ridge_same_prior'), risk


def predict(s,z):
    """Development-only selector, provided to test parsimony on future groups."""
    return dispatch(s,z)[0]


def run(root,out):
    out.mkdir(parents=True,exist_ok=False)
    code = dict(pins(), geometry_response_select=digest(Path(__file__)))
    files = [p for t in TASKS for p in paths(root,t)]
    plan = dict(scope='post hoc development simplification', seeds=SEEDS, pins=code,
                hashes=[digest(p) for p in files], threshold=THRESHOLD, arms=ARMS,
                tasks=TASKS, layouts=LAYOUTS, references=16, sensors=0, objects=154,
                hypothesis='sharing only for incomplete coverage, linear when PRESS <= 10%')
    if code['geometry_response'] != PIN:
        raise ValueError('changed main algorithm')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    summary = []
    with (out/'rows.jsonl').open('x') as f:
        for task in TASKS:
            train,z,y,sd,g = dataset(root,task)
            for layout in LAYOUTS:
                rows = {m:[] for m in ARMS}
                chosen = []
                for seed in SEEDS:
                    s = reference(train,seed,layout)
                    meta = dict(task=task,layout=layout,seed=seed,order=fingerprint(g),
                                inputs=fingerprint(s['x'],s['q'],s['y'],z['x'],z['q']))
                    for m in np.random.default_rng(seed).permutation(ARMS):
                        t = perf_counter()
                        risk = None
                        choice = m
                        if m in ('choose','partial_pool'):
                            pred, choice, risk = dispatch(s,z,m=='choose')
                        else:
                            pred, _ = run_model(s,z,m,task)
                        dt = perf_counter()-t
                        if not (0 < dt <= 60):
                            raise ValueError('budget')
                        r = dict(meta,model=m,seconds=dt,choice=choice,risk=risk,
                                 **score(pred,y,sd))
                        rows[m].append(r)
                        f.write(json.dumps(r,allow_nan=False)+'\n')
                    if not np.array_equal(rows['choose'][-1]['groups'],rows[rows['choose'][-1]['choice']][-1]['groups']):
                        raise ValueError('selector used wrong model')
                    chosen.append(rows['choose'][-1]['choice'])
                    f.flush()
                for m in ARMS:
                    x,y0 = [np.array([r['groups'] for r in rows[a]]) for a in ('choose',m)]
                    summary.append(dict(task=task,layout=layout,model=m,
                                        linear_count=chosen.count('linear_same_prior'),
                                        shared_count=chosen.count(PRIMARY),
                                        ridge_count=chosen.count('ridge_same_prior'),
                                        **paired(x,y0),median_s=np.median([r['seconds'] for r in rows[m]])))
                print(task,layout,'complete',flush=True)
    if code != dict(pins(),geometry_response_select=digest(Path(__file__))) or plan['hashes'] != [digest(p) for p in files]:
        raise ValueError('changed experiment')
    write(out/'scores.csv',summary)
    (out/'complete').write_text(digest(out/'rows.jsonl'))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opt=p.parse_args()
    run(opt.root,opt.out)
