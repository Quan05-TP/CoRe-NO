"""Post hoc solver diagnostic, no edits to the locked reference predictor.

Hold the full geometry and forcing priors fixed. Compare eight iterations with
an adaptive stopping rule determined exclusively by fitted reference templates.
"""
from .geometry_response_run import (np, Path, argparse, json, perf_counter, digest, paths,
                                    pins, dataset, PRIMARY, TASKS, LAYOUTS, PIN, op, reference,
                                    fingerprint, score, SEEDS)
from .geometry_response_select import SEEDS as EXTRA
from .geometry_response_report import paired, write

PANELS = SEEDS+EXTRA
ARMS = ('locked8','adaptive','no_template','direct32')
TOL = 1.e-4
MAX_ITER = 80


def fit(s,z,steps=None):
    """Independent reconstruction of the rank-one iteration with diagnostics."""
    op.checked(s,z)
    q, inv = np.unique(s['q'].reshape(-1,2),axis=0,return_inverse=True)
    q = q.astype(float)
    n,m,c = s['y'].shape
    inv = inv.reshape(n,m)
    obs = np.zeros((n,len(q),c))
    mask = np.zeros((n,len(q)))
    mask[np.arange(n)[:,None],inv]=1.
    obs[np.arange(n)[:,None],inv] = s['y']
    if mask.sum(0).min()<4 or mask.sum()!=n*m:
        raise ValueError('insufficient reference support')
    F, G, _ = op.memory_basis(s,z)
    mu = obs.sum(0)/mask.sum(0)[:,None]
    laws = op.support_laws(s,q,inv,mu)
    w = np.exp(-np.minimum((np.linalg.norm(q-.5,axis=1)/.32)**6,25.))
    w /= w.sum()
    gram = np.einsum('ns,ni,nj->sij',mask,F,F)
    rhs = np.einsum('nsc,ni->sic',obs,F)
    eye = np.eye(F.shape[1])
    lam = .001
    prior = np.zeros_like(rhs)
    logs = []
    for j in range(c):
        Y, b = obs[:,:,j],mu[:,j]
        floor = max(.1*np.mean(b*b),1.e-16)
        old = np.zeros((len(b),F.shape[1]))
        change = residual = 0.
        count = 0
        for k in range(MAX_ITER if steps is None else steps):
            wt = w/np.maximum(b*b,floor)
            H = F.T@((mask@(wt*b*b))[:,None]*F)
            f = F.T@(Y@(wt*b))
            u = np.linalg.solve(H+lam*eye,f)
            amp = F@u
            b = (amp@Y)/((amp*amp)@mask).clip(1.e-10)
            now = b[:,None]*u
            # Compare products rather than b or u. Their opposite rescalings
            # describe the same factorization.
            change = np.linalg.norm(now-old)/max(np.linalg.norm(now),1.e-12)
            old = now
            count = k+1
            if steps is None and count>=8 and change<TOL:
                break
        prior[:,:,j] = old
        if count:
            residual = np.sqrt(np.sum(wt*(Y-mask*amp[:,None]*b)**2))
        logs.append(dict(channel=j+1,iteration=count,relative_change=float(change),
                         weighted_residual=float(residual)))
    coef = np.linalg.solve(gram+lam*eye,rhs+lam*prior)
    field = np.einsum('ki,sic->ksc',G,coef,optimize=True)
    pred, _ = op.spatial_fit(s,q,field,mu,laws,z['q'][0].astype(float))
    return pred, logs


def run(root, base):
    out = base/'convergence'
    out.mkdir(exist_ok=False)
    code = dict(pins(),geometry_response_convergence=digest(Path(__file__)),
                geometry_response_select=digest(Path(__file__).with_name('geometry_response_select.py')))
    sources = [p for t in TASKS for p in paths(root,t)]
    hashes = [digest(p) for p in sources]
    if code['geometry_response']!=PIN:
        raise ValueError('prediction source mismatch')
    cache = {}
    for folder in ('paired','simplify'):
        d = base/folder
        plan = json.loads((d/'plan.json').read_text())
        if plan['hashes']!=hashes or digest(d/'rows.jsonl')!=(d/'complete').read_text():
            raise ValueError('prior paired data mismatch')
        for line in (d/'rows.jsonl').read_text().splitlines():
            r = json.loads(line)
            if r['model'] in (PRIMARY,'ridge_same_prior'):
                cache[r['task'],r['seed'],r['layout'],r['model']] = r
    plan = dict(scope='post hoc. Failure on 75206 motivated this audit.',
                tasks=TASKS,layouts=LAYOUTS,seeds=PANELS,arms=ARMS,hashes=hashes,pins=code,
                references=16,sensors=0,objects=154,max_iter=MAX_ITER,tolerance=TOL,
                criterion='relative change in product b times u, minimum 8 iterations')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    tables, logs = [], []
    with (out/'rows.jsonl').open('x') as f:
        for t in TASKS:
            train,z,y,sd,g = dataset(root,t)
            for layout in LAYOUTS:
                groups = {m:[] for m in ARMS}
                for seed in PANELS:
                    s = reference(train,seed,layout)
                    meta = dict(task=t,layout=layout,seed=seed,order=fingerprint(g),
                                inputs=fingerprint(s['x'],s['q'],s['y'],z['x'],z['q']))
                    for m in np.random.default_rng(seed).permutation(ARMS):
                        fixed = dict(locked8=8,adaptive=None,no_template=0,direct32=32)[m]
                        start = perf_counter()
                        pred,diag = fit(s,z,steps=fixed)
                        dt = perf_counter()-start
                        if not 0 < dt < 60:
                            raise ValueError('time')
                        r = dict(meta,model=m,seconds=dt,**score(pred,y,sd))
                        if m in ('locked8','no_template'):
                            tag = PRIMARY if m=='locked8' else 'ridge_same_prior'
                            ref = cache[t,seed,layout,tag]
                            if (ref['inputs']!=meta['inputs'] or ref['order']!=meta['order'] or
                                not np.allclose(r['groups'],ref['groups'],rtol=1.e-9,atol=1.e-10)):
                                raise ValueError('failed independent replay')
                        f.write(json.dumps(r,allow_nan=False)+'\n')
                        groups[m].append(r)
                        for d in diag:
                            logs.append(dict(task=t,layout=layout,seed=seed,model=m,**d))
                    f.flush()
                for m in ARMS:
                    x,y0 = [np.array([r['groups'] for r in groups[a]]) for a in ('adaptive',m)]
                    tables.append(dict(task=t,layout=layout,model=m,**paired(x,y0),
                                      median_s=np.median([r['seconds'] for r in groups[m]])))
                print(t,layout,'complete',flush=True)
    if digest(Path(__file__))!=code['geometry_response_convergence'] or pins()['geometry_response']!=PIN:
        raise ValueError('changed algorithm')
    write(out/'scores.csv',tables)
    write(out/'iterations.csv',logs)
    (out/'complete').write_text(digest(out/'rows.jsonl'))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opt=p.parse_args()
    run(opt.root,opt.out)
