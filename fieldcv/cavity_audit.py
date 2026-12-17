"""Exploratory follow-up on previously used LDC development objects."""
from .ldc_confirm import dataset, predict as old_predict, ARMS, reference, Path, np
import argparse
import csv
import json
import hashlib
from time import perf_counter
from . import cavity_core as core

MODELS = ('quadratic', 'lag_auto_pair', 'lag_stretch', 'finite_diff',
          'end', 'one_window', 'no_offset', 'linear_only', 'no_amplitude')
SEEDS = tuple(range(60001, 60021))


def model(s, z, name):
    if name in ARMS:
        return old_predict(s,z,*ARMS[name])
    opt = {'quadratic':{},'finite_diff':dict(style='lag'), 'one_window':dict(style='two'),
           'end':dict(style='end'), 'no_offset':dict(offset=False),
           'linear_only':dict(harmonics=False),'no_amplitude':dict(amplitude=False)}
    return core.predict(s,z,**opt[name])


def report(loss, times, n=10000):
    rng = np.random.default_rng(8001)
    means = loss[:,:,:,0].mean((1,2))
    boot = []
    m,s,g,_ = loss.shape
    for j in range(0,n,100):
        k = min(100,n-j)
        def sample(size):
            idx = rng.integers(size,size=(k,size)) + size*np.arange(k)[:,None]
            return np.bincount(idx.ravel(),minlength=k*size).reshape(k,size)/size
        scores = np.einsum('msn,bs,bn->bm',loss[:,:,:,0],sample(s),sample(g),optimize=True)
        boot.append(1-scores[:,:1]/scores)
    lo,hi = np.percentile(np.vstack(boot),[2.5,97.5],axis=0)
    for i,name in enumerate(MODELS):
        diff = loss[i,:,:,0]-loss[0,:,:,0]
        values = dict(model=name,mean_rmse=means[i],gain=1-means[0]/means[i],lo=lo[i],hi=hi[i],
                      seed_wins=(diff.mean(1)>0).sum(),object_wins=(diff.mean(0)>0).sum(),
                      seconds=np.median(times[i]),worst_decile=np.quantile(loss[i,:,:,0],.9))
        values.update({f'channel{c}':v for c,v in enumerate(loss[i].mean((0,1))[1:])})
        yield values


def audit(root, out):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    plan = dict(development_only=True, seeds=SEEDS, methods=MODELS,
                primary=MODELS[0], control=MODELS[1],
                reference='16 shared objects, complete 42-site exterior', sensor_count=0,
                partition='ldc_confirm dataset after first 96 local calibration objects',
                objects=540, files={p.name:digest(p) for p in (Path(__file__),Path(core.__file__))})
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    train,queries,y,sd,g=dataset(root)
    z={k:v[96:] for k,v in queries.items()}
    truth=y[96:]
    if truth.shape!=(540,841,3) or len(set(g[96:]))!=540:
        raise ValueError('development shape or groups')
    loss = np.full((len(MODELS),len(SEEDS),540,4),np.nan)
    timings = np.full(loss.shape[:2],np.nan)
    for j,seed in enumerate(SEEDS):
        s=reference(train,seed,'full')
        for i in np.random.default_rng(seed).permutation(len(MODELS)):
            t=perf_counter()
            pred=model(s,z,MODELS[i])
            timings[i,j]=perf_counter()-t
            if pred.shape!=truth.shape or not (0<timings[i,j]<=60):
                raise ValueError(MODELS[i])
            e=((pred-truth)/sd)**2
            loss[i,j]=np.sqrt(np.column_stack([e.mean((1,2)),e.mean(1)]))
        print(seed, round(loss[0,j,:,0].mean(),6),flush=True)
    if not np.isfinite(loss).all():
        raise ArithmeticError('nonfinite')
    if any(digest(Path(__file__).with_name(name))!=h for name,h in plan['files'].items()):
        raise ValueError('code changed')
    np.savez_compressed(out/'errors.npz',errors=loss,seconds=timings)
    rows=list(report(loss,timings))
    with (out/'metrics.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('Complete',len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    audit(args.root,args.out)
