"""Evaluate a bounded correction on new thermal pairs and retrospective airfoils."""
from universal.run import (CONFIG, SEEDS, OLD, BLIND_REFS, verify, initialize, init_worker,
                           ProcessPoolExecutor, mp, engine, View, digest, dump, require,
                           load, construct, SimpleNamespace, Path, np, torch, sys, time, zipfile)
from universal.evaluate import ordinary, airfoil
from universal.guard import Guard
from universal import blind
from cht import generate as gen


def independent(smoke):
    require(not smoke, 'production only')
    new = [(f'test-{s}-blind-{base+i}',base+i)
           for s,base in [('id',9615000),('ood',9625000)] for i in range(16)]
    earlier = {n for flag in [False,True] for _,n in gen.cases(flag)}
    require(not earlier.intersection(n for _,n in new), 'overlap with prior')
    return new


def generate(root, i):
    blind._cases = independent
    return blind.worker(root, i, torch.device('cuda',i))

VIEWS = ('test', 'test_2x', 'test_4x')
SPLITS = ('AG', 'AR', 'AA', 'CH')


def central(z):
    return (z[:, 1] >= .375) & (z[:, 1] < .625)


@torch.no_grad()
def score(old, prior, root, task, seed):
    device = torch.device('cuda', torch.cuda.current_device())
    engine.seed_all(seed)
    args = SimpleNamespace(data=old/'data', **CONFIG)
    name = f'{task}-{seed}'
    path = root/(name+'.json')
    if path.is_file():
        return name
    print('begin', device, name, flush=True)
    tr = View(args.data, task, 'train')
    rec = load(prior/'freeze.json')['models'][name]
    field,_ = construct(tr, prior/'runs', args, device, seed, frozen=rec)
    field.set_weights(rec['calibration'])
    probe = Guard(field)
    obs = View(root/'blind-data' if task=='CH' else args.data,task,'test',tr)
    x = engine.to_tensor(obs.observations(slice(None)),device)
    report = {k:v.cpu().numpy().astype(float).tolist() for k,v in probe.monitor(x).items()}
    dump(root/(name+'-monitor.json'),report)
    del obs,x
    if task != 'CH':
        result = {'test':airfoil(probe, args.data)}
    else:
        require(not central(tr.q).any(), 'training data in withheld slab')
        args.support = 4
        historical = {}
        for m in BLIND_REFS:
            code = f'CH-{m}-{seed}'
            p = old/'results'/code/'best.pt'
            require(digest(p)==load(prior/'design.json')['historical'][code], 'changed '+code)
            net = engine.make(dict(method=m, task='CH'), tr, args, device)
            net.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            historical['Past'+m] = net.eval()
        result = {}
        for key in VIEWS:
            view = View(root/'blind-data', task, key, tr)
            inside = central(view.q)
            require(view.mask is None and inside.sum()*4 == len(inside), 'unexpected grid')
            methods = ordinary(probe, view)
            if key=='test':
                view.mask = np.broadcast_to(inside, (view.n, view.Q))
                slab = ordinary(probe, view)
                for r in slab.values():
                    r.pop('thermal',None)
                result['center'] = slab
                view.core, view.mask = view.mask, None
            for m, net in historical.items():
                engine.seed_all(seed)
                r = engine.evaluate(net, tr, view, args, device, seed, final=True)
                if key=='test':
                    slab[m] = r.pop('core')
                methods[m] = r
            result[key] = methods
    dump(path, result)
    return name


def run(old, prior, root):
    start = time.time()
    root.mkdir(exist_ok=True, parents=True)
    require(load(prior/'state.json')['phase']=='complete', 'incomplete first stage')
    require(digest(old/'results/manifest.json')==OLD, 'changed inputs')
    design = load(prior/'design.json')
    require(load(prior/'freeze.json')['design']==digest(prior/'design.json'), 'changed freeze')
    base = Path(__file__).resolve().parents[1]
    for name, signature in design['source'].items():
        require(digest(base/name)==signature, 'changed dependency '+name)
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    require(len(devices)==4 and devices==design['devices'], 'changed devices')
    print(devices, flush=True)
    pin = {f.name:digest(f) for f in Path(__file__).parent.glob('guard*.py')}
    initialize(root/'guard_design.json', dict(source=pin, freeze=digest(prior/'freeze.json'),
               unified=digest(prior/'results.zip'), splits=list(SPLITS), slab=[.375,.625]))
    for flag in (False, True):
        verify(old, load(old/'results/manifest.json'), flag)
    workers = [ProcessPoolExecutor(1, mp_context=mp.get_context('spawn'), initializer=init_worker,
                                   initargs=(i,)) for i in range(4)]
    from concurrent.futures import wait, FIRST_COMPLETED
    pending = iter((t,s) for t in SPLITS for s in SEEDS)
    active, result = {}, {}
    def advance(i):
        entry = next(pending,None)
        if entry is not None:
            active[workers[i].submit(score,old,prior,root,*entry)] = i
    try:
        ch = root/'blind-data'/'CH'
        blind._cases = independent
        if not ch.exists():
            generating = [w.submit(generate, root, i) for i,w in enumerate(workers)]
            require(sum(f.result() for f in generating)==32, 'incomplete generation')
            blind.merge(root)
        meta = load(ch/'provenance.json')
        require(list(meta['family_records'])==[k for k,s in independent(False)],'wrong families')
        for k, row in meta['splits'].items():
            require(digest(ch/(k+'.npz'))==row['sha256'], 'changed CH')
        for i in range(4):
            advance(i)
        total = len(SPLITS)*len(SEEDS)
        for i in range(total):
            f = next(iter(wait(active,return_when=FIRST_COMPLETED)[0]))
            name = f.result()
            advance(active.pop(f))
            print('guard',i+1,total,name,round(time.time()-start,1),flush=True)
            task, seed = name.split('-')
            for view, methods in load(root/(name+'.json')).items():
                dest = result.setdefault(task, {}).setdefault(view, {})
                for m, data in methods.items():
                    d = dest.setdefault(m, {})
                    require(seed not in d, 'duplicate')
                    d[seed] = data
    finally:
        for w in workers:
            w.shutdown(wait=True)
    dump(root/'guard.json', result)
    dump(root/'state.json', dict(phase='complete', elapsed=time.time()-start))
    def export(p):
        with zipfile.ZipFile(p, 'w', zipfile.ZIP_DEFLATED) as z:
            for fn in ('design.json','freeze.json'):
                z.write(prior/fn, fn)
            z.write(root/'blind-data/CH/provenance.json','blind_provenance.json')
            for t in SPLITS:
                for s in SEEDS:
                    n = f'{t}-{s}-monitor.json'
                    z.write(root/n,n)
            for fn in ('guard_design.json','guard.json','state.json'):
                z.write(root/fn,fn)
    engine.atomic(root/'results.zip', export)
    print('complete',digest(root/'results.zip'),round(time.time()-start,1),flush=True)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
