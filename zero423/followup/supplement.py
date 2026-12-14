"""Fully scheduled strong baselines and independent physics controls on fixed cohorts."""
from followup import runner as r
from followup import panel
from followup.geometry import Geometry
from followup.spatial import Spatial, KERNELS, _solve, _kernel, _sq, _idw
from baselines import GeometryFNO
import engine
from engine import digest, load, dump, require, to_tensor, View
import sys
import time
import traceback
import torch
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import zipfile

CONFIG = dict(r.CONFIG, steps=5000)
LONG = [('LDC', 'C'), ('HX', 'G'), ('AR', 'GF'), ('AR', 'GF0'), ('AR', 'Innovation'), ('AR', 'LANO')]
FIRST = r.ORIGINAL_MAKE


class NoPressure(GeometryFNO):
    def forward(self, x, q, ctx=None):
        return super().forward(torch.cat((x[..., :8], torch.zeros_like(x[..., 8:])), -1), q, ctx)


def _factory(row, train, args, device):
    if row['method'] == 'GF0':
        return NoPressure(train.din, train.dout, args.width).to(device)
    return FIRST(row, train, args, device)


def recipe(task, method, seed):
    return dict(task=task, method=method, seed=seed, run=f'{task}-{method}-{seed}')


def summarize(test, pred):
    truth = (test.y-test.ym)/test.ys
    require(np.isfinite(pred).all() and test.mask is None and test.weight is None, 'expected complete uniform core')
    diff = (pred-truth).astype('f8')
    res = engine.scores((diff**2).mean(1), test.groups, test.ys)
    bias = (diff.mean(0)**2).mean(0)
    dynamic = (diff**2).mean((0, 1))-bias
    res.update(mean_mse=bias.tolist(), variation_mse=dynamic.tolist(),
               variation_energy=truth.astype('f8').var(0).mean(0).tolist())
    return res


def panel_fields(model, view, args, device):
    """All views keep the same independently trained neural turbulence output."""
    out = []
    for i in range(0, view.n, args.batch):
        ids = np.arange(i, min(i+args.batch, view.n))
        q = to_tensor(view.q[ids], device)
        x = to_tensor(view.observations(ids), device)
        neutral = model(x, q)
        wall = to_tensor(view.x[ids], device).double()
        sol = panel.solve(wall)
        fields = panel.predict(sol, q.double()).float()
        phys = (fields-to_tensor(view.ym[:3], device))/to_tensor(view.ys[:3], device)
        stream = torch.cat((wall[:, :1, 3:5], wall[:, :1, 7:8]*0), -1).float()
        stream = (stream-to_tensor(view.ym[:3], device))/to_tensor(view.ys[:3], device)
        def append_turbulence(y):
            return torch.cat((y, neutral[..., 3:]), -1)
        out.append(torch.stack([neutral]+[append_turbulence(v) for v in phys.unbind(1)]
                      +[append_turbulence(stream.expand_as(neutral[..., :3]))], 1).cpu().numpy())
    return np.concatenate(out)


def area(test):
    w = test.weight.astype('f8').copy()
    if test.mask is not None:
        w *= test.mask
    return w/w.sum(1, keepdims=True)


def fit_panel(tr, model, args, device):
    val = View(args.data, tr.task, 'val', tr)
    fields = panel_fields(model, val, args, device)
    e = (val.y-tr.ym)/tr.ys-fields[:, 0]
    d = fields[:, 2]-fields[:, 0]
    w = area(val)[..., None]
    return r.shrink((e*d*w).sum(1), (d*d*w).sum(1)).tolist()


def score_panel(model, test, args, device, alpha):
    fields = panel_fields(model, test, args, device)
    results = {}
    w = area(test)
    y = (test.y-test.ym)/test.ys
    base = fields[:, 0]
    def measure(name, v):
        require(np.isfinite(v).all(), 'nonfinite '+name)
        results[name] = engine.scores(((v-y)**2*w[..., None]).sum(1), test.groups, test.ys)
    for j, name in enumerate(('GF0', 'Kutta', 'Pressure', 'Shifted', 'Stream')):
        measure(name, fields[:, j])
        if j in (1, 2, 3):
            measure('Mix'+name, base+(fields[:, j]-base)*np.asarray(alpha))
    return dict(results=results, effective_samples=np.quantile(1./(w*w).sum(1), [0.,.1,.5,.9,1.]).tolist())


def spatial_controls(tr, te, device):
    x = te.observations(slice(None))
    geo = Geometry(tr)
    runs = {'Geometry': summarize(te, geo.predict(x, te.q))}
    for simple in (True, False):
        model = Spatial(tr, simple=simple).to(device)
        run = 'IDW' if simple else 'Spatial'
        pred = grid(model, te, device)
        runs[run+'Ridge'] = summarize(te, pred)
        model.trend.zero_()
        runs[run+'Mean'] = summarize(te, grid(model, te, device))
    # Single kernel shared by every channel and both components.
    kind = KERNELS[model.cv_mse.sum((0, 1)).argmin()]
    model = Spatial(tr)
    a, q = tr.q.astype('f8'), te.q.astype('f8')
    dist = _sq(q, a)
    w = _idw(dist)
    if kind != 'idw':
        basis, extra = _solve(a, kind)
        w = np.column_stack((_kernel(dist, kind, np), np.ones(len(q)), q)) @ basis + w@extra
    probes = model(torch.from_numpy(x), torch.from_numpy(np.broadcast_to(tr.q, (te.n, *tr.q.shape)).copy())).numpy()
    runs['SingleKernel'] = dict(summarize(te, w@probes), kernel=kind)
    # Same driver, same predicted probes as Geometry. Replace its spatial prior.
    fixed = geo.predict(x, tr.q)
    runs['GeometryIDW'] = summarize(te, _idw(dist)@fixed)
    return runs


def grid(net, te, device):
    pred = []
    for i in range(0, te.n, 8):
        ids = np.arange(i, min(i+8, te.n))
        out = net(to_tensor(te.observations(ids), device),
                  to_tensor(te.q, device)[None].expand(len(ids), -1, -1))
        pred.append(out.cpu().numpy())
    return np.concatenate(pred)


def evaluate_job(root, previous, args, device, row, phase):
    task, name, method = row['task'], row['run'], row['method']
    path = root/'runs'/name
    if phase == 'fit':
        rec = r.fit_one(row, path, args, device)
        if method == 'GF0':
            tr, net = r.reconstruct(row, path, args, device, rec)
            with torch.no_grad():
                rec['mixture'] = fit_panel(tr, net, args, device)
        return rec
    target = root/'scores'/(name+'.json')
    if target.exists():
        return load(target)
    if phase == 'control':
        tr = View(args.data, task, 'train')
        te = View(args.data, task, 'test', tr)
        if method == 'Control':
            result = spatial_controls(tr, te, device)
        else:
            old = previous/'runs'/name
            rec = load(previous/'freeze.json')['fits'][name]
            _, net = r.reconstruct(row, old, args, device, rec)
            if method == 'B':
                estimates = [engine.evaluate(net, tr, te, args, device, row['seed']+j*10007, final=True)
                             for j in range(3)]
                keys = list(estimates[0]['mse_by_group'])
                means = np.mean([[e['mse_by_group'][k] for k in keys] for e in estimates], axis=0)
                result = dict(main=engine.scores(means, keys, tr.ys),
                              banks=[e['error'] for e in estimates])
            else:
                result = dict(main=summarize(te, grid(net, te, device)))
    else:
        rec = load(root/'freeze.json')['fits'][name]
        if task == 'AR' and method != 'GF0':
            result = r.score_one(row, path, args, device, rec)
        else:
            tr, net = r.reconstruct(row, path, args, device, rec)
            te = View(args.data, task, 'test', tr)
            if method == 'GF0':
                result = score_panel(net, te, args, device, rec['mixture'])
            else:
                result = dict(main=summarize(te, grid(net, te, device)))
    dump(target, result)
    return result


def job(i, root, previous, row, phase):
    torch.set_num_threads(1)
    torch.cuda.set_device(i)
    torch.cuda.reset_peak_memory_stats(i)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    r.ORIGINAL_MAKE = _factory
    args = SimpleNamespace(data=previous/'data', **CONFIG)
    with torch.set_grad_enabled(phase == 'fit'):
        return evaluate_job(root, previous, args, torch.device('cuda', i), row, phase)


def run(root, previous):
    start = time.time()
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    require(len(devices) == 4 and all('A800' in n for n in devices), 'four A800 GPUs required')
    print(devices, flush=True)
    rows = [recipe(t, m, seed) for seed in r.SEEDS for t, m in LONG]
    controls = [recipe(t, 'Control', 0) for t in ('LDC','HX')]
    controls += [row for row in r.rows() if row['method'] in ('B', 'Spatial', 'IDW')]
    inputs = load(previous/'full.json')
    def check(splits):
        for task in inputs:
            for name in splits:
                require(digest(previous/'data'/task/(name+'.npz')) == inputs[task][name]['sha256'], 'changed data')
    check(('train', 'val'))
    here = Path(__file__).resolve().parent
    source = {p.name:digest(p) for p in [*here.glob('*.py'), *here.parent.glob('*.py')]}
    design = dict(config=CONFIG, rows=rows, controls=controls, source=source, data=inputs,
                  original=digest(previous/'freeze.json'))
    r.initialize(root/'design.json', design)
    workers = [ProcessPoolExecutor(1, mp_context=r.mp.get_context('spawn')) for _ in range(4)]
    def stage(phase, jobs):
        active, finished, queue = {}, {}, iter(jobs)
        def add(i):
            row = next(queue, None)
            if row:
                active[workers[i].submit(job, i, root, previous, row, phase)] = i, row['run']
        for i in range(4):
            add(i)
        while True:
            state = dict(phase=phase, done=len(finished), total=len(jobs), elapsed=round(time.time()-start, 1),
                         time=time.time(), active={str(i):name for i,name in active.values()})
            print(phase, len(finished), state['elapsed'], state['active'], flush=True)
            dump(root/'state.json', state)
            if not active:
                return finished
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for f in done:
                i, name = active.pop(f)
                finished[name] = f.result()
                add(i)
    try:
        fits = stage('fit', rows)
        r.initialize(root/'freeze.json', dict(fits=fits, design=digest(root/'design.json')))
        check(('test',))
        scores = stage('score', rows)
        controls = stage('control', controls)
    finally:
        for worker in workers:
            worker.shutdown(wait=True)
    dump(root/'result.json', dict(design=design, fits=fits, scores=scores, controls=controls,
                                   freeze=digest(root/'freeze.json'), elapsed=time.time()-start))
    def pack(path):
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
            for n in ('design','freeze','result'):
                z.write(root/(n+'.json'), n+'.json')
    engine.atomic(root/'results.zip', pack)
    print('complete', digest(root/'results.zip'), flush=True)
    dump(root/'state.json', dict(phase='complete', elapsed=time.time()-start, done=len(fits), time=time.time()))


if __name__ == '__main__':
    import fcntl
    prev, dest = (Path(p).resolve() for p in sys.argv[1:])
    require(prev != dest and prev not in dest.parents, 'keep original untouched')
    dest.mkdir(exist_ok=True)
    (dest/'scores').mkdir(exist_ok=True)
    with (dest/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        try:
            run(dest, prev)
        except BaseException:
            dump(dest/'state.json', dict(phase='error', detail=traceback.format_exc()[-2500:]))
            raise
