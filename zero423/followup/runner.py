"""Four GPU follow-up, run from zero423 via python -m followup.runner ORIGINAL OUTPUT."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
import zipfile

import torch
import numpy as np
import engine
from engine import dump, load, require, digest, View, to_tensor
from followup import cohort
from followup.spatial import Spatial
from followup.innovation import Innovation, Intervention, shrink

SEEDS = (71, 89, 107)
COMMON = ('P', 'S', 'I', 'PM', 'DK', 'NP', 'B')
PLAN = {'LDC': ('Spatial', 'IDW', 'G', 'C')+COMMON, 'HX': ('Spatial', 'IDW', 'G', 'C')+COMMON,
        'AR': ('Innovation', 'GF', 'T')+COMMON}
CONFIG = dict(batch=8, steps=2500, width=64, queries=512, lr=.001, support=4,
              support_points=64, bf16=False, chunk=4096, val_cases=0, validate=500)
ORIGINAL_MAKE = engine.make


def rows():
    return [dict(task=t, method=m, seed=s, run=f'{t}-{m}-{s}') for s in SEEDS
            for j in range(11) for t, methods in PLAN.items() for m in methods[j:j+1]]


def make(row, train, args, device):
    m = row['method']
    if m in ('P', 'PM'):
        net = Intervention(train.din, train.dout, args.width, 'P', train.task)
        net.mse_only = m == 'PM'
    elif m == 'Innovation':
        net = Innovation(train, args.width)
    elif m in ('Spatial', 'IDW'):
        net = Spatial(train, args.width, simple=m == 'IDW')
    else:
        return ORIGINAL_MAKE(row, train, args, device)
    return net.to(device)


def reconstruct(row, folder, args, device, fit):
    engine.seed_all(row['seed'])
    train = View(args.data, row['task'], 'train')
    net = make(row, train, args, device)
    path = folder/'best.pt'
    require(fit['run'] == row['run'] and digest(path) == fit['sha256'], 'weight hash')
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return train, net.eval()


@torch.no_grad()
def calibrate(train, net, args, device):
    val = View(args.data, train.task, 'val', train)
    require(val.mask is None and len(set(val.groups)) == val.n, 'expected one validation case per geometry')
    dots, powers = [], []
    for start in range(0, val.n, args.batch):
        ids = np.arange(start, min(start+args.batch, val.n))
        x, q = to_tensor(val.observations(ids), device), to_tensor(val.q[ids], device)
        base, update = net.parts(x, q)
        error = to_tensor((val.y[ids]-train.ym)/train.ys, device)-base
        w = to_tensor(val.weight[ids], device).unsqueeze(-1)
        w = w/w.sum(1, keepdim=True)
        dots.extend((w*error*update).sum(1).cpu().numpy())
        powers.extend((w*update.square()).sum(1).cpu().numpy())
    dots, powers = np.asarray(dots, float), np.asarray(powers, float)
    return dict(alpha=shrink(dots, powers).tolist(), groups=val.n,
                cross=dots.mean(0).tolist(), energy=powers.mean(0).tolist())


def fit_one(row, folder, args, device):
    if (folder/'receipt.json').exists():
        rec = load(folder/'receipt.json')
        require(rec['run'] == row['run'] and digest(folder/'best.pt') == rec['sha256'], 'invalid resume')
        return rec
    engine.make = make
    rec = engine.fit(row, folder, args, device)
    tr, net = reconstruct(row, folder, args, device, rec)
    rec['buffer_elements'] = sum(p.numel() for p in net.buffers())
    if isinstance(net, Innovation):
        rec['calibration'] = calibrate(tr, net, args, device)
    if isinstance(net, Spatial):
        rec['kernels'] = net.kernels
        rec['ranks'] = [net.driver_rank, net.field_rank]
    dump(folder/'receipt.json', rec)
    return rec


class Variant(torch.nn.Module):
    def __init__(self, net, mode):
        super().__init__()
        self.net, self.mode = net, mode

    def forward(self, x, q, ctx=None):
        a, d = self.net.parts(x, q, permuted=self.mode == 'permuted', missing=self.mode == 'noReadings')
        if self.mode == 'anchor':
            return a
        return a+d if self.mode == 'raw' else a+self.net.alpha*d


def score_one(row, folder, args, device, rec):
    train, net = reconstruct(row, folder, args, device, rec)
    test = View(args.data, row['task'], 'test', train)
    m, seed = row['method'], row['seed']
    banks = 3 if m in ('P', 'PM', 'S', 'DK', 'NP') else 1
    result = {}
    def record(name, model):
        estimates = []
        for i in range(banks):
            engine.seed_all(seed + i*10007)
            estimates.append(engine.evaluate(model, train, test, args, device, seed+i*10007, final=True))
        losses = [e['mse_by_group'] for e in estimates]
        keys = list(losses[0])
        means = np.mean([[b[k] for k in keys] for b in losses], axis=0)
        out = engine.scores(means, keys, train.ys)
        out['bank_errors'] = [e['error'] for e in estimates]
        if 'raw_normal_90_coverage' in estimates[0]:
            out['coverage90'] = float(np.mean([e['raw_normal_90_coverage'] for e in estimates]))
        result[name] = out
    if m == 'P':
        for name, s, t in [('main', False, False), ('noSourcePrivate', True, False),
                           ('noTargetPrivate', False, True), ('neither', True, True)]:
            net.no_source, net.no_target = s, t
            record(name, net)
    elif m == 'Innovation':
        net.alpha.copy_(torch.as_tensor(rec['calibration']['alpha']))
        for name in ('main', 'anchor', 'raw', 'permuted', 'noReadings'):
            record(name, Variant(net, name))
        require(result['anchor'] == result['noReadings'], 'missing-response fallback failed')
    else:
        record('main', net)
    return result


def worker(i, row, root, config, rec):
    torch.set_num_threads(1)
    torch.cuda.set_device(i)
    torch.cuda.reset_peak_memory_stats(i)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda', i)
    args = SimpleNamespace(data=root/'data', **config)
    folder = root/'runs'/row['run']
    if rec is None:
        return fit_one(row, folder, args, device)
    return score_one(row, folder, args, device, rec)


def initialize(path, value):
    if path.exists():
        require(load(path) == value, 'changed '+path.name)
    else:
        dump(path, value)


def run(original, root, start):
    require(torch.cuda.device_count() == 4, '4 devices required')
    devices = [torch.cuda.get_device_name(i) for i in range(4)]
    require(all('A800' in name for name in devices), 'expected 4 A800 GPUs')
    print(devices, 'torch', torch.__version__, flush=True)
    here = Path(__file__).resolve().parent
    files = list(here/f for f in ('runner.py', 'cohort.py', 'spatial.py', 'innovation.py'))
    files += [here.parent/(f+'.py') for f in ('engine','episodes','conditional_layer','network',
                                              'baselines','other_data','public_data')]
    design = dict(rows=rows(), config=CONFIG, source={f.name:digest(f) for f in files},
                  devices=devices, torch=str(torch.__version__), numpy=str(np.__version__))
    initialize(root/'design.json', design)
    def status(phase, done=0, active=None):
        state = dict(phase=phase, done=done, total=len(rows()), active=active or {},
                     elapsed=round(time.time()-start, 1), time=time.time())
        dump(root/'state.json', state)
        print(phase, done, state['elapsed'], active or '', flush=True)
    status('prepare')
    data = root/'data'
    inputs = cohort.prepare(original, data, 'fit')
    for item in inputs.values():
        item['test'].pop('sha256', None)
    initialize(root/'inputs.json', inputs)
    workers = [ProcessPoolExecutor(1, mp_context=mp.get_context('spawn')) for _ in devices]
    def schedule(phase, frozen=None):
        order = iter(rows())
        active, finished = {}, {}
        def submit(i):
            row = next(order, None)
            if row is not None:
                name = row['run']
                rec = frozen[name] if frozen is not None else None
                fut = workers[i].submit(worker, i, row, root, CONFIG, rec)
                active[fut] = (i, name)
        for i in range(4):
            submit(i)
        while active:
            status(phase, len(finished), {str(i):n for i,n in active.values()})
            complete, _ = wait(active, return_when=FIRST_COMPLETED)
            for f in complete:
                i, n = active.pop(f)
                finished[n] = f.result()
                submit(i)
        status(phase, len(finished))
        return finished
    try:
        fits = schedule('fit')
        initialize(root/'freeze.json', dict(design=digest(root/'design.json'),
                   inputs=digest(root/'inputs.json'), fits=fits))
        status('holdout')
        full = cohort.prepare(original, data, 'score')
        initialize(root/'full.json', full)
        scores = schedule('score', fits)
    finally:
        for w in workers:
            w.shutdown(wait=True)
    doc = dict(design=design, data=full, fits=fits, scores=scores,
               freeze=digest(root/'freeze.json'), elapsed=time.time()-start)
    dump(root/'result.json', doc)
    def pack(path):
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for n in ('result','design','inputs','freeze','full'):
                z.write(root/(n+'.json'), n+'.json')
    engine.atomic(root/'results.zip', pack)
    print('results.zip', digest(root/'results.zip'), flush=True)
    status('complete', len(fits))


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('original', type=Path)
    parser.add_argument('output', type=Path)
    params = parser.parse_args()
    root = params.output.resolve()
    original = params.original.resolve(strict=True)
    require(original != root and original not in root.parents, 'output must be separate')
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root/'results.zip').exists() and load(root/'state.json')['phase'] == 'complete':
            print('already complete')
            return
        start = time.time()
        try:
            run(original, root, start)
        except BaseException:
            dump(root/'state.json', dict(phase='error', detail=traceback.format_exc()[-2500:]))
            raise


if __name__ == '__main__':
    main()
