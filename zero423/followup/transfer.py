"""Score the fixed pressure update on the entire original AirfRANS core."""
from followup import runner as r
from followup import panel
from engine import digest, load, dump, scores, View, require
from pathlib import Path
import torch
import numpy as np
import time
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

TASKS = ('AR','AA','AG')
NAMES = ('Kutta','Pressure','Shifted','Lift')


def lift_gamma(x, sol):
    """Pressure force quadrature and the lift-circulation relation."""
    (start, t, length), _, speed, flow, _ = sol
    taps = x[:, 7::15]
    mid = start+.5*length[..., None]*t
    dist = torch.cdist(mid, taps[..., :2]*x.new_tensor([8.,4.]))
    top = taps[:, :, 1].reshape(len(x), 2, 8).mean(-1).argmax(1)
    upper = torch.arange(t.shape[1], device=x.device) < t.shape[1]//2
    first = torch.arange(16, device=x.device) < 8
    same = (top[:, None, None] == 0) == (upper[:, None] == first[None])
    idx = dist.masked_fill(~same, float('inf')).argmin(-1)
    pressure = taps[..., 8].gather(1, idx)/speed[:, 0].square()
    normal = -panel._rot(t)
    force = (pressure*length*panel._dot(normal, panel._rot(flow))).sum(1)
    return (force/length.sum(1)).clamp(-.85, .85)


@torch.no_grad()
def shard(base, i, tasks):
    torch.set_num_threads(1)
    torch.cuda.set_device(i)
    device = torch.device('cuda', i)
    results = {}
    for task in tasks:
        train = View(base, task, 'train')
        folder = base/task/'test'
        keys = ['x','y','q','weight','group','mask','wall','core']
        d = {k:np.load(folder/(k+'.npy'), mmap_mode='r', allow_pickle=False) for k in keys}
        mu, sd = [torch.as_tensor(a[:3], device=device, dtype=torch.double) for a in (train.ym,train.ys)]
        values = []
        for j in range(i, len(d['x']), 4):
            choose = d['core'][j] & d['mask'][j]
            require(choose.any() and not (d['wall'][j] & choose).any(), 'bad core')
            def tensor(a):
                return torch.as_tensor(a, dtype=torch.double, device=device)
            x = tensor(d['x'][j:j+1].copy())
            require(x[:, 7::15, 7].min() == 1, 'missing pressure')
            sol = panel.solve(x)
            full = (*sol[:-1], torch.cat((sol[-1], lift_gamma(x, sol)[:, None]), dim=1))
            q = tensor(d['q'][j, choose])
            y = tensor(d['y'][j, choose, :3])
            w = tensor(d['weight'][j, choose])
            ss = torch.zeros(4, 3, dtype=torch.double, device=device)
            for pos in range(0, len(q), 16384):
                s = slice(pos, pos+16384)
                model = panel.predict(full, q[None,s])[0]
                ss += ((((model-mu)/sd-(y[s]-mu)/sd)**2)*w[None,s,None]).sum(1)
            estimate = (ss/w.sum()).cpu().numpy()
            require(np.isfinite(estimate).all(), 'nonfinite estimate')
            values.append((j,str(d['group'][j]),estimate,len(q)))
            if len(values)%40 == 0:
                print(task, i, len(values), flush=True)
        results[task] = (values, train.ys[:3], len(d['x']))
    return results


def main(old, out):
    t0 = time.time()
    out.mkdir(exist_ok=True)
    require(old.resolve() not in out.resolve().parents and old.resolve() != out.resolve(), 'separate output')
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    require(len(cards) == 4 and all('A800' in n for n in cards), 'expected four A800 GPUs')
    print(cards, flush=True)
    manifest = old/'results/manifest.json'
    root = old/'data'
    info = load(manifest)
    result = dict(manifest_sha256=digest(manifest), source={p.name:digest(p) for p in
                  (Path(__file__), Path(panel.__file__))}, tasks={}, sizes={})
    for task in TASKS:
        path = root/task/'provenance.json'
        require(digest(path) == info['data'][task], 'input manifest changed')
        for part in ['train','test']:
            for key, pin in load(path)['splits'][part]['sha256'].items():
                if key in ('x.npy','q.npy','weight.npy','y.npy','core.npy','group.npy','mask.npy','wall.npy'):
                    require(digest(root/task/part/key) == pin, 'input changed '+key)
        print('verified', task, round(time.time()-t0,1), flush=True)
    with ProcessPoolExecutor(4, mp_context=r.mp.get_context('spawn')) as pool:
        workers = [pool.submit(shard, root, i, TASKS) for i in range(4)]
        pieces = [f.result() for f in workers]
    for task in TASKS:
        rows = sorted(v for d in pieces for v in d[task][0])
        require([v[0] for v in rows] == list(range(pieces[0][task][2])), 'missing cases')
        groups = [v[1] for v in rows]
        v = np.array([item[2] for item in rows])
        result['tasks'][task] = {name:scores(v[:, j], groups, pieces[0][task][1]) for j,name in enumerate(NAMES)}
        result['sizes'][task] = dict(cases=len(rows), nodes=sum(v[3] for v in rows))
        print(task, result['sizes'][task], flush=True)
    result['seconds'] = time.time()-t0
    dump(out/'result.json', result)
    def pack(p):
        with zipfile.ZipFile(p, 'w', zipfile.ZIP_DEFLATED) as z:
            z.write(out/'result.json', 'result.json')
            for task in TASKS:
                for m in ('GF','S','P'):
                    for seed in (13,29,47):
                        run = f'{task}-{m}-{seed}'
                        z.write(old/'results'/run/'scores.json', 'runs/'+run+'/scores.json')
    r.engine.atomic(out/'results.zip', pack)
    print('complete', digest(out/'results.zip'), round(time.time()-t0,1), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
