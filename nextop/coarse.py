"""Known-equation CPU comparators for the two synthetic benchmarks.

Call once for a batch of public inputs, before any label is available.

    import numpy as np
    from nextop import coarse

    # x is [B,128,8] in original token order and units. q is [B,M,2]
    # or a single shared cloud [M,2]. Both are NumPy arrays.
    field, cost = coarse.predict(task, x, q, n=16)
    # Only after forecasts are committed, use unscaled target values.
    scores = coarse.evaluate(field, y, w, train_sd=training_sd)

field has shape [B,M,1] and raw physical units. Alternatively, convert the
prediction with the common training mean/SD and pad its channels to four
before runner.score. Never pass the centered neural-network encoding as x.

This comparator knows the PDE, material token convention, boundary profiles,
and discretization family. It refits no parameters. It solves on 16 or 24
cells per axis, never on the reference grid. The numerical primitives are
shared with the generator to isolate discretization and interpolation error.
Report its single-CPU inference cost separately from learned model training.

Run a training-only timing and consistency exercise from the checkout root:

    python -B -m nextop.coarse --count 64 --repeat 3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
from time import perf_counter_ns, process_time_ns

if __name__ == '__main__':
    for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                  'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[_name] = '1'

import numpy as np
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

from . import synthetic


GRIDS = (16,24)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _batch(x, q):
    a = np.asarray(x,dtype=np.float64)
    b = np.asarray(q,dtype=np.float64)
    _require(a.ndim==3 and len(a)>0 and a.shape[1:]==(128,8) and np.isfinite(a).all(),
             'expected finite physical tokens [B,128,8]')
    if b.ndim==2:
        b = np.broadcast_to(b,(len(a),*b.shape))
    _require(b.ndim==3 and len(b)==len(a) and b.shape[1]>0 and b.shape[2]==2
             and np.isfinite(b).all() and b.min()>=0. and b.max()<=1.,
             'expected nonempty unit-square queries [B,M,2] or [M,2]')
    # Reject masked coefficients or permuted/normalized token grids.
    _require(np.all(a[:,:32,0]==0.) and np.all(a[:,32:64,0]==1.) and
             np.allclose(a[:,:64,1],np.tile(np.linspace(0.,1.,32),2),rtol=0.,atol=1.e-6)
             and np.all(a[:,64:96,4]==1.) and np.all(a[:,96:,4]==2.)
             and np.all(a[:,64:,5]>0.) and np.all(a[:,64:96,5]==a[:,64:65,5])
             and np.all(a[:,96:,5]==a[:,96:97,5]) and np.all(a[:,:,6:] == a[:,:1,6:])
             and np.all(a[:,:,6]>=0.),'invalid physical slot layout or masked coefficient')
    return a,b


def _interpolate(u, points, walls):
    """Cell-center bilinear interpolation with prescribed Dirichlet faces.

    The grid axes are (row=y, column=x). The two outer intervals in either
    dimension are only half a cell wide. The top and bottom faces are zero.
    """
    n = len(u)
    nodes = np.r_[0.,(np.arange(n)+.5)/n,1.]
    grid = np.zeros((n+2,n+2),dtype=np.float64)
    grid[1:-1,1:-1] = u
    grid[1:-1,0],grid[1:-1,-1] = walls
    ij = np.searchsorted(nodes,points,side='right').clip(1,n+1)-1
    i,j = ij.T
    tx,ty = ((points-nodes[ij])/(nodes[ij+1]-nodes[ij])).T
    return ((1.-ty)*((1.-tx)*grid[j,i]+tx*grid[j,i+1]) +
            ty*((1.-tx)*grid[j+1,i]+tx*grid[j+1,i+1]))


def _solve(task, x, q, n, steps):
    # No training labels, evaluation labels, or reference-grid solve.
    op = synthetic._assemble(synthetic.medium(x,n))
    gamma = float(x[0,6])
    if task=='Coated':
        walls = synthetic._boundary(x,n,0)[0]
        u,_ = synthetic._coated(op,gamma,walls,False)
    else:
        boundary = synthetic._boundary(x,n,steps)
        u,_ = synthetic._pulse(op,gamma,boundary,x[0,7],False)
        walls = boundary[-1]
    return _interpolate(u,q,walls)


def predict(task, x, q, *, n=16):
    """Return float64 [B,M,1] physical predictions and JSON-compatible costs.

    The timer includes validation, material reconstruction, assembly,
    integration, interpolation and output checks. Thread-pool setup,
    transfer from external devices, data generation and scoring are excluded.
    Process CPU time includes all threads in this process and may be coarse
    on short runs. Benchmark in an isolated process and report wall time too.
    """
    _require(task in synthetic.TASKS,'unknown PDE')
    _require(type(n) is int and n in GRIDS and n<synthetic.GRID,'unsupported coarse grid')
    # Keep the wave update at or below the reference Courant number.
    steps = math.ceil(synthetic.STEPS*n/synthetic.GRID) if task=='Pulse' else 0
    # A first MKL query can load the OpenMP runtime on Windows. Discover
    # this before constructing the controller that applies the limits.
    threadpool_info()
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        _require(all(p['num_threads']==1 for p in pools),'single-thread limit failed')
        tick, cpu = perf_counter_ns(),process_time_ns()
        values,queries = _batch(x,q)
        _require(np.all(values[:,0,7]>0.) if steps else np.all(values[:,0,7]==0.),
                 'time slot disagrees with PDE')
        out = np.empty((*queries.shape[:2],1),dtype=np.float64)
        for i,(v,points) in enumerate(zip(values,queries)):
            out[i,:,0] = _solve(task,v,points,n,steps)
        _require(np.isfinite(out).all(),'non-finite coarse prediction')
        cpu_s = (process_time_ns()-cpu)*1.e-9
        wall_s = (perf_counter_ns()-tick)*1.e-9
    cost = dict(task=task,n=n,steps=steps,cells=n*n,objects=len(out),queries=out.shape[1],
                dtype='float64',backend='CPU',threads=1,
                pools=[p['internal_api'] for p in pools],
                cpu_seconds=cpu_s,wall_seconds=wall_s,
                cpu_ms_per_object=cpu_s*1000/len(out),wall_ms_per_object=wall_s*1000/len(out))
    return out,cost


def evaluate(pred, target, w=None, *, train_sd):
    """Separate scorer for physical tensors and a fixed training-only scale."""
    y = np.asarray(target,dtype=float)
    p = np.asarray(pred,dtype=float)
    s = np.asarray(train_sd,dtype=float)
    _require(y.ndim==3 and y.shape[-1]==1 and min(y.shape)>0 and y.shape==p.shape
             and np.isfinite(y).all() and np.isfinite(p).all(),'bad physical arrays')
    _require(s.size==1 and np.isfinite(s).all() and (s>=0.).all(),'invalid training scale')
    sd = max(float(s.item()),1.e-7)
    weights = np.ones(y.shape[:2]) if w is None else np.asarray(w,dtype=float)
    _require(weights.shape==y.shape[:2] and np.isfinite(weights).all()
             and weights.min()>=0. and np.all(weights.sum(1)>0.),'invalid weights')
    mass = weights/weights.sum(1,keepdims=True)
    raw = np.sqrt((mass*(p[:,:,0]-y[:,:,0])**2).sum(1))
    _require(np.isfinite(raw).all(),'non-finite error')
    return dict(train_sd=sd,objects=len(y),physical_rmse=float(raw.mean()),
                rmse=float((raw/sd).mean()),physical_errors=raw.tolist(),errors=(raw/sd).tolist())


def benchmark(count=64, repeat=3):
    """Train-only practice on the 192 exterior sites, no model tuning."""
    _require(type(count) is int and count>0 and type(repeat) is int and repeat>0,
             'positive count and repeat required')
    reports = []
    for task in synthetic.TASKS:
        rows = list(synthetic.generate(task,'train',synthetic.SEED,count))
        x,q,y,w = [np.stack([r[k] for r in rows]) for k in ('x','q','y','w')]
        sd = y.std(dtype=np.float64)
        for n in GRIDS:
            predict(task,x[:1],q[:1],n=n)
            runs = []
            first = None
            for _ in range(repeat):
                pred,cost = predict(task,x,q,n=n)
                if first is None:
                    first = pred
                _require(np.array_equal(first,pred),'nondeterministic CPU execution')
                runs.append(cost)
            scores = evaluate(first,y,w,train_sd=sd)
            reports.append(dict(task=task,n=n,timings=runs,
                median_wall_ms=float(np.median([r['wall_ms_per_object'] for r in runs])),
                median_cpu_ms=float(np.median([r['cpu_ms_per_object'] for r in runs])),
                **scores))
    return dict(split='train',layout='exterior',seed=synthetic.SEED,count=count,
                repeat=repeat,warmup_objects=1,python=platform.python_version(),
                numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
                results=reports)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count', type=int, default=64)
    p.add_argument('--repeat', type=int, default=3)
    args = p.parse_args()
    print(json.dumps(benchmark(args.count,args.repeat),allow_nan=False,indent=2))
