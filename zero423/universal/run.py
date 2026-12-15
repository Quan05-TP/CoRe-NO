"""Run all seven fixed protocols on four devices, then open held-out labels."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
import zipfile

import numpy as np
import torch
import engine
from engine import View, require, load, dump, digest
from universal.fit import construct, variants, AIR
from universal.evaluate import evaluate
from universal import blind

SEEDS = (13,29,47)
TASKS = ('CH','AR','AA','AG','LK','HX','LDC')
BLIND_REFS = ('NP','CF','S','P')
OLD = 'f6d2da1fb15623d975dca31bdc9c3dec0f53ee226510f4e39c1929ebb4c9a757'
CONFIG = dict(batch=8, steps=5000, width=64, queries=512, lr=.001, support=0,
              support_points=64, bf16=False, chunk=4096, val_cases=0, validate=500)


def verify(old, manifest, test):
    for task in TASKS:
        folder = old/'data'/task
        p = folder/'provenance.json'
        require(digest(p)==manifest['data'][task], 'provenance changed '+task)
        for split, block in load(p)['splits'].items():
            if split not in ('train','val','test','test_2x','test_4x','test_pre'):
                continue
            if split.startswith('test') != test:
                continue
            pin = block['sha256']
            if isinstance(pin, str):
                require(digest(folder/(split+'.npz'))==pin, 'modified '+task+split)
            else:
                for k, h in pin.items():
                    if k in ('x.npy','q.npy','y.npy','weight.npy','group.npy',
                             'core.npy','wall.npy','mask.npy'):
                        require(digest(folder/split/k)==h, 'modified '+task+split+k)


def init_worker(i):
    torch.set_num_threads(1)
    torch.cuda.set_device(i)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def work(old, root, phase, name):
    i = torch.cuda.current_device()
    device = torch.device('cuda', i)
    torch.cuda.reset_peak_memory_stats(i)
    if phase == 'generate':
        blind.worker(root, int(name), device)
        return
    task, number = name.split('-')
    seed = int(number)
    engine.seed_all(seed)
    args = SimpleNamespace(data=old/'data', **CONFIG)
    folder = root/'runs'
    target = root/(phase+'-'+name+'.json')
    if target.exists():
        return
    if phase == 'confirm' and task != 'CH':
        tr = View(args.data, 'CH', 'train')
        args.support = 4
        rid = f'CH-{task}-{seed}'
        f = old/'results'/rid/'best.pt'
        pin = load(old/'results'/rid/'fit.json')['sha256']
        require(digest(f) == pin, 'prior weights changed '+rid)
        net = engine.make(dict(method=task,task='CH'), tr, args, device)
        net.load_state_dict(torch.load(f,map_location=device,weights_only=True))
        result = {}
        for key in ('test','test_pre','test_2x','test_4x'):
            engine.seed_all(seed)
            view = View(root/'blind-data','CH',key,tr)
            res = engine.evaluate(net,tr,view,args,device,seed,final=True)
            result[key] = {'Past'+task:res}
        dump(target, result)
        return
    tr = View(args.data, task, 'train')
    if phase == 'fit':
        model, fits = construct(tr,folder,args,device,seed,fit=True)
        cal = model.calibrate(View(args.data,task,'val',tr))
        model.set_weights(cal)
        dump(target, dict(fits=fits, calibration=cal))
        return
    freeze = load(root/'freeze.json')
    rec = load(root/('fit-'+name+'.json'))
    require(freeze['models'][name]==rec, 'changed model receipt')
    model,_ = construct(tr,folder,args,device,seed,frozen=rec)
    model.set_weights(rec['calibration'])
    data = root/'blind-data' if phase=='confirm' else args.data
    dump(target, evaluate(model,data))


def join(root, phase, keys):
    result = {}
    for name in keys:
        task, seed = name.split('-')
        if phase=='confirm':
            task = 'CH'
        for view, methods in load(root/(phase+'-'+name+'.json')).items():
            dest = result.setdefault(task, {}).setdefault(view, {})
            for method, score in methods.items():
                r = dest.setdefault(method, {})
                require(seed not in r, 'repeated row')
                r[seed] = score
    return result


def package(old, root):
    def write(file):
        with zipfile.ZipFile(file, 'w', zipfile.ZIP_DEFLATED) as z:
            for n in ('design.json','freeze.json','scores.json','blind.json','error.json','state.json'):
                if (root/n).is_file():
                    z.write(root/n, n)
            if (root/'blind-data/CH/provenance.json').exists():
                z.write(root/'blind-data/CH/provenance.json', 'blind_provenance.json')
            z.write(old/'results/manifest.json', 'manifest.json')
            for t in TASKS:
                n = t+'-P-13/scores.json'
                z.write(old/'results'/n, 'runs/'+n)
    engine.atomic(root/'results.zip', write)


def initialize(p, record):
    if p.exists():
        require(load(p)==record, 'incompatible '+p.name)
    else:
        dump(p, record)

def run(old, root):
    now = time.time()
    root.mkdir(exist_ok=True, parents=True)
    require(old.resolve()!=root.resolve() and old.resolve() not in root.resolve().parents,
            'separate output is required')
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print('devices', devices, flush=True)
    require(len(devices)==4 and all('A800' in d for d in devices), 'four A800s required')
    p = old/'results/manifest.json'
    require(digest(p)==OLD, 'wrong original manifest')
    source = Path(__file__).resolve().parents[1]
    files = [f for folder in (source, source/'cht', source/'followup', source/'universal')
             for f in folder.glob('*.py') if not f.name.startswith('test_')]
    design = dict(config=CONFIG, tasks=list(TASKS), seeds=list(SEEDS), old=OLD, devices=devices,
                  source={f.relative_to(source).as_posix():digest(f) for f in files},
                  torch=str(torch.__version__), numpy=str(np.__version__), historical={})
    for method in BLIND_REFS:
        for s in SEEDS:
            n = f'CH-{method}-{s}'
            design['historical'][n] = load(old/'results'/n/'fit.json')['sha256']
    initialize(root/'design.json', design)
    verify(old, load(p), False)
    order = [f'{t}-{s}' for s in SEEDS for t in TASKS]
    confirm = [f'{t}-{s}' for s in SEEDS for t in ('CH',)+BLIND_REFS]
    print('planned fits', sum(len(variants(t)) for t in TASKS)*len(SEEDS), flush=True)
    workers = [ProcessPoolExecutor(1, mp_context=mp.get_context('spawn'),
                                   initializer=init_worker, initargs=(i,)) for i in range(4)]
    def status(phase, count=0, total=0, active=None):
        state = dict(phase=phase, done=count, total=total, active=active or {},
                     elapsed=round(time.time()-now,1), time=time.time())
        dump(root/'state.json',state)
        print(phase, count, total, state['elapsed'], active or '', flush=True)
    def schedule(phase, names):
        pending = iter(names)
        active = {}
        def submit(i):
            n = next(pending,None)
            if n is not None:
                future = workers[i].submit(work,old,root,phase,n)
                active[future] = (i,n)
        for i in range(4):
            submit(i)
        done = 0
        while active:
            status(phase, done, len(names), {str(i):n for i,n in active.values()})
            complete, _ = wait(active, return_when=FIRST_COMPLETED)
            for f in complete:
                i, n = active.pop(f)
                f.result()
                done += 1
                submit(i)
        status(phase, done, len(names))
    try:
        schedule('fit', order)
        frozen = dict(design=digest(root/'design.json'),
                      models={k:load(root/('fit-'+k+'.json')) for k in order})
        initialize(root/'freeze.json', frozen)
        print('freeze', digest(root/'freeze.json'), flush=True)
        verify(old, load(p), True)
        schedule('score', [f'{t}-{s}' for t in ('AG','AR','AA','CH','LDC','LK','HX') for s in SEEDS])
        dump(root/'scores.json', join(root,'score',order))
        package(old,root)
        fresh = root/'blind-data/CH'
        if not fresh.exists():
            schedule('generate', list('0123'))
            blind.merge(root)
        meta = load(fresh/'provenance.json')
        for k, row in meta['splits'].items():
            require(digest(fresh/(k+'.npz'))==row['sha256'], 'invalid CH '+k)
        schedule('confirm',confirm)
        dump(root/'blind.json', join(root,'confirm',confirm))
        status('complete', len(order), len(order))
        package(old, root)
        print('complete', digest(root/'results.zip'), round(time.time()-now,1), flush=True)
    finally:
        for worker in workers:
            worker.shutdown(wait=True)


if __name__ == '__main__':
    prior, output = map(Path, sys.argv[1:])
    try:
        run(prior,output)
    except BaseException:
        failure = traceback.format_exc()
        print(failure, flush=True)
        dump(output/'state.json',dict(phase='error',detail=failure[-900:]))
        dump(output/'error.json',dict(error=failure))
        raise
