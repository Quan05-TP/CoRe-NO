"""One command per node. Fit on sparse source labels, freeze all rows, then score."""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import time
import traceback
import uuid
from pathlib import Path

from .plans import plan


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    tmp = path.with_name('.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding='utf8')
    os.replace(tmp, path)


def verify(spec):
    if spec.get('version') != 1 or spec.get('evaluation') not in ('validation','frozen'):
        raise ValueError('unknown study')
    seen = set()
    for r in spec['rows']:
        key = r['id']
        if not re.fullmatch(r'[A-Za-z0-9][a-zA-Z0-9._-]*',key) or key in seen:
            raise ValueError('unsafe or duplicate id')
        seen.add(key)
        train, target = map(set,(r['domains'],r['targets']))
        if not train or not target or any(not re.fullmatch('[a-zA-Z0-9]+',t) for t in train|target):
            raise ValueError('unknown input')
        if r['track']=='transfer':
            if train & target:
                raise ValueError('target seen in training')
        elif train!=target or r['track'] not in ('single','joint'):
            raise ValueError('bad training scope')
        if r['budget'] not in ('steps','time') or min(r['steps'],r['seconds'])<=0:
            raise ValueError('bad budget')
    if not seen:
        raise ValueError('empty study')
    return spec['rows']


def pin(root, spec):
    tasks = {t for r in spec['rows'] for t in r['domains']+r['targets']}
    inputs = {t:digest(root/t/'provenance.json') for t in tasks}
    base = Path(__file__).resolve().parent.parent
    sources = {}
    from importlib.util import find_spec
    for package in ('response','atlas','zero423'):
        folder = Path(next(iter(find_spec(package).submodule_search_locations))).resolve()
        if folder != (base/package).resolve():
            raise ValueError('deploy the pinned dependency next to response: '+package)
        sources.update({f.relative_to(base).as_posix():digest(f) for f in folder.rglob('*.py')
                        if not f.name.startswith('test_')})
    return dict(spec=spec,inputs=inputs,sources=sources,root=str(root))


def frozen(rows, out):
    weights = {}
    for r in rows:
        k=r['id']
        d=read(out/'done'/(k+'.json'))
        sha=digest(out/'weights'/(k+'.pt'))
        if (d['id']!=k or d['sha256']!=sha or not math.isfinite(d['val']) or
                d['spec_sha256']!=hashlib.sha256(json.dumps(r,sort_keys=True,allow_nan=False).encode()).hexdigest()
                or (r['budget']=='steps' and d['steps']!=r['steps'])):
            raise ValueError('invalid receipt '+k)
        weights[k]=sha
    return dict(weights=weights,lock=digest(out/'study.json'))


def failed(out):
    return any(out.glob('error-*.json'))


def wait_for(path, out, peers=(), limit=86400):
    start=time.monotonic()
    while not path.exists():
        if failed(out) or time.monotonic()-start>limit:
            raise RuntimeError('failed waiting for '+path.name)
        for pulse in peers:
            if (pulse.exists() and time.time()-pulse.stat().st_mtime>600):
                raise RuntimeError('peer heartbeat expired')
        time.sleep(2)


def worker(rows, root, out, rank, world, gpu, score):
    import torch
    torch.set_num_threads(1)
    if gpu is not None:
        torch.cuda.set_device(gpu)
    dev='cpu' if gpu is None else 'cuda:'+str(gpu)
    if score:
        from .score import score as func
    else:
        from .fit import fit as func
    # All workers attempt all jobs once. Atomic mkdir is the GPFS work claim.
    # A failed attempt keeps its claim until the operator starts a clean run.
    phase = 'score' if score else 'fit'
    destination = out/('scored' if score else 'done')
    ordered=rows[rank::world]+[r for i,r in enumerate(rows) if i%world!=rank]
    for r in ordered:
        if failed(out):
            raise RuntimeError('a peer failed')
        key=r['id']
        if (destination/(key+'.json')).exists():
            continue
        claim=out/'claims'/(phase+'-'+key)
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        write(claim/'start.json',dict(pid=os.getpid(),rank=rank,at=time.time()))
        print(phase,'starting',rank,key,flush=True)
        try:
            result=func(r,root,out,dev)
            if result['id']!=key:
                raise ValueError('job key mismatch')
        except BaseException:
            write(out/f'error-{phase}-{rank}.json',dict(id=key,trace=traceback.format_exc()))
            raise
        print(phase,'done',rank,key,result.get('steps',''),result.get('val',''),flush=True)
        del result
        if gpu is not None:
            torch.cuda.empty_cache()


def dispatch(args,rows,score=False):
    out=args.out
    phase='score' if score else 'fit'
    directory=out/('scored' if score else 'done')
    processes=[]
    size=args.gpus or 1
    ctx=mp.get_context('spawn')
    peers=[out/f'{phase}-{i}.pulse' for i in range(args.nodes)]
    pulse=peers[args.node]
    pulse.touch()
    for g in range(size):
        p=ctx.Process(target=worker,args=(rows,args.root,out,args.node*size+g,
                                         args.nodes*size,g if args.gpus else None,score))
        p.start()
        processes.append(p)
    previous=-1
    while True:
        pulse.touch()
        if any(p.exitcode not in (None,0) for p in processes) or failed(out):
            write(out/f'error-{phase}-node-{args.node}.json',dict(codes=[p.exitcode for p in processes]))
            raise RuntimeError('worker failed, freeze withheld')
        if all(p.exitcode==0 for p in processes):
            break
        n=len(list(directory.glob('*.json')))
        if n!=previous:
            print(phase, n, '/',len(rows),flush=True)
            previous=n
        time.sleep(2)
    write(out/f'{phase}-complete-{args.node}.json',dict(count=len(rows)))
    for i in range(args.nodes):
        wait_for(out/f'{phase}-complete-{i}.json',out,[peers[i]])
    if {f.stem for f in directory.glob('*.json')}!={r['id'] for r in rows}:
        raise RuntimeError('incomplete '+phase)


def execute(a,spec):
    rows=verify(spec)
    out=a.out
    if out==a.root or a.root in out.parents or out in a.root.parents:
        raise ValueError('overlapping input and output')
    if a.node==0:
        # Fail on stale state. A half-scored study must never be tuned again.
        out.mkdir(parents=True,exist_ok=False)
        for name in ('weights','done','claims','scored'):
            (out/name).mkdir()
    else:
        wait_for(out/'study.json',out,limit=1200)
    try:
        manifest=pin(a.root,spec)
        if a.node==0:
            write(out/'study.json',manifest)
        if read(out/'study.json')!=manifest:
            raise RuntimeError('plan, source or inputs differ')
        write(out/f'joined-{a.node}.json',dict(at=time.time()))
        for i in range(a.nodes):
            wait_for(out/f'joined-{i}.json',out,limit=1200)
        dispatch(a,rows)
        if a.node==0:
            if pin(a.root,spec)!=manifest:
                raise RuntimeError('study changed during training')
            freeze=frozen(rows,out)
            if spec['evaluation']=='frozen':
                write(out/'freeze.json',freeze)
            else:
                write(out/'validation-lock.json',freeze)
        if spec['evaluation']=='frozen':
            wait_for(out/'freeze.json',out,limit=3600)
            if read(out/'freeze.json')['lock']!=digest(out/'study.json'):
                raise ValueError('wrong freeze')
            dispatch(a,rows,True)
        if a.node==0:
            from .report import generate, validation
            if spec['evaluation']=='frozen':
                generate(rows,out)
            else:
                validation(rows,out)
            write(out/'finished.json',dict(at=time.time(),count=len(rows),stage=spec['evaluation']))
        wait_for(out/'finished.json',out,limit=7200)
    except BaseException:
        write(out/f'error-node-{a.node}.json',dict(trace=traceback.format_exc()))
        raise


def main(argv=None):
    for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[key]='1'
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--plan',type=Path)
    p.add_argument('--study',choices=['local','cluster'],default='local')
    p.add_argument('--node',type=int,default=0)
    p.add_argument('--nodes',type=int,default=1)
    p.add_argument('--gpus',type=int,default=1,help='GPU workers per host, 0 for one CPU worker')
    a=p.parse_args(argv)
    if a.gpus<0 or not 0<=a.node<a.nodes:
        p.error('invalid device or node count')
    a.root,a.out=a.root.resolve(),a.out.resolve()
    execute(a,read(a.plan) if a.plan else plan(a.study))


if __name__=='__main__':
    main()
