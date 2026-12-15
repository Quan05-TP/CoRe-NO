"""Fail-closed four-worker DAG with a single global scoring barrier."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
MATRIX=HERE/'matrix.csv'


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def manifest():
    with MATRIX.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    if digest(MATRIX)!='257bf24426a0c4271a8508d9b80becddfabef25252c895840746351df734d015': raise ValueError('changed matrix')
    seen=set()
    for row in rows:
        deps=set(filter(None,row['depends_on'].split('|')))
        if not deps<=seen or row['id'] in seen:
            raise ValueError('invalid DAG')
        seen.add(row['id'])
    if (len(rows),sum(r['stage']=='tune' for r in rows),sum(int(r['cap_A800_min']) for r in rows))!=(1321,396,47100):
        raise ValueError('manifest drift')
    return rows


def preflight(root):
    from . import public, twins
    from .episodes import TASKS
    hashes={}
    missing=[t for t in TASKS if not (root/t/'provenance.json').is_file()]
    if missing: raise FileNotFoundError(f'Incomplete inputs: {missing}')
    for task in TASKS:
        check=twins.verify if task in ('Darcy','Transport') else public.verify
        print(task,check(root/task),flush=True)
        hashes[task]=digest(root/task/'provenance.json')
    return hashes


def init_worker(rank,threads=2):
    import torch
    global DEVICE
    torch.set_num_threads(threads)
    if rank>=0:
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
    DEVICE=torch.device('cpu' if rank<0 else 'cuda:'+str(rank))


def worker(row,root,out,score,smoke):
    from . import train
    import torch
    if not score:
        return train.fit(row,root,out,DEVICE,smoke)
    from .episodes import Cases
    from .evaluate import evaluate
    key=row['id']
    rec=json.loads((out/'freeze.json').read_text())[key]
    train.seed_all(int(row['seed']))
    data=Cases(root,row['task'],'train') if row['track']=='single' else None
    model=train.build(row,rec['config'],data,DEVICE)
    path=out/rec['path']
    if digest(path)!=rec['sha256']: raise ValueError('checkpoint changed '+key)
    model.load_state_dict(torch.load(path,weights_only=True,map_location=DEVICE))
    file=out/'scores'/(key+'.csv')
    model.eval()
    evaluate(model,row,root,file,DEVICE,smoke=bool(smoke))
    receipt=dict(key=key,score=digest(file))
    train.write(receipt,out/'scored'/(key+'.json'))
    return receipt


def freeze(rows,out):
    from .train import write
    data={}
    common={}
    for r in rows:
        key=r['id']
        d=json.loads((out/'done'/(key+'.json')).read_text())
        path='weights/'+key+'.pt'
        if d['key']!=key or digest(out/path)!=d['sha256']: raise RuntimeError('corrupt fit '+key)
        d['path']=path
        if r['track']=='exposure':
            group=(r['task'],r['seed'])
            common[group]=min(common.get(group,5000),500*(d['steps']//500))
        data[key]=d
    for r in rows:
        if r['track']=='exposure':
            step=common[r['task'],r['seed']]
            if step<500: raise RuntimeError('no common 500-step exposure checkpoint')
            d=data[r['id']]
            d['path']=f"state/{r['id']}.{step}.pt"
            d['sha256']=digest(out/d['path'])
            d['shared_step']=step
    path=out/'freeze.json'
    if path.exists():
        if json.loads(path.read_text())!=data: raise RuntimeError('freeze conflict')
    else: write(data,path)


def schedule(rows,root,out,pools,score=False,smoke=0):
    from .train import write
    stage='scored' if score else 'done'
    done=set()
    pending=[]
    for r in rows:
        if score and r['stage']=='tune': continue
        path=out/stage/(r['id']+'.json')
        if path.is_file():
            if score and digest(out/'scores'/(r['id']+'.csv'))!=json.loads(path.read_text())['score']:
                raise RuntimeError('corrupt export '+r['id'])
            done.add(r['id'])
        else: pending.append(r)
    pending.sort(key=lambda r:(-int(r['cap_A800_min'])*(3 if r['stage']=='tune' else 1),r['task'],r['model']))
    running={}
    free=list(pools)
    while pending or running:
        for row in pending.copy():
            if not free: break
            if not score and any(x and x not in done for x in row['depends_on'].split('|')): continue
            pool=free.pop()
            f=pool.submit(worker,row,root,out,score,smoke)
            running[f]=pool,row
            pending.remove(row)
        if not running: raise RuntimeError('unmet dependencies')
        write(dict(stage=stage,count=len(done),active=[r['id'] for _,r in running.values()],
                   remaining=len(pending)+len(running),at=time.time()),out/'progress.json')
        for f in wait(running,return_when=FIRST_COMPLETED).done:
            pool,r=running.pop(f)
            result=f.result()
            print(stage,len(done)+1,result,flush=True)
            done.add(r['id'])
            free.append(pool)
    write(dict(stage=stage,count=len(done),remaining=0,active=[],at=time.time()),out/'progress.json')


def worker_ranks(lanes):
    if not 1<=lanes<=8:
        raise ValueError('select one to eight concurrent fits per GPU')
    return list(range(4))*lanes


def launch(args):
    import torch
    from .train import write
    out=args.out.resolve()
    root=args.root.resolve()
    rows=manifest()
    smoke=args.smoke
    if smoke:
        rows=[r for r in rows if r['task']==args.task and r['track']=='single' and
              r['model'] in args.models and (r['stage']=='tune' or r['seed']=='13')]
        if not rows or len(rows)!=4*len(set(args.models)): raise ValueError('unknown smoke task or model')
        inputs={'diagnostic':str(root)}
    else:
        inputs=preflight(root)
        if args.check: return
        if torch.cuda.device_count()!=4 or not all('A800' in torch.cuda.get_device_name(i) for i in range(4)):
            raise RuntimeError('requires four allocated A800 devices')
    runtime={} if smoke else dict(gpu=[torch.cuda.get_device_name(i) for i in range(4)],
                                   torch=str(torch.__version__),cuda=torch.version.cuda,
                                   lanes_per_gpu=args.lanes_per_gpu)
    lock=dict(inputs=inputs,manifest=digest(MATRIX),smoke=smoke,runtime=runtime,
              code={str(p.relative_to(HERE.parent)):digest(p) for p in
                    [*HERE.rglob('*.py'),*(HERE.parent/'zero423').rglob('*.py')]},
              ids=[r['id'] for r in rows])
    if (out/'lock.json').is_file():
        if json.loads((out/'lock.json').read_text())!=lock: raise ValueError('locked run changed')
    else:
        if any((out/d).exists() for d in ['done','scores','state']): raise ValueError('unlocked artifacts')
        write(lock,out/'lock.json')
    for d in ['state','done','weights','scores','scored']: (out/d).mkdir(exist_ok=True)
    if not smoke:
        from .merge import import_shards
        import_shards(args.imports,out,rows,inputs,torch.cuda.get_device_name(0))
    ranks=([-1] if args.cpu or not torch.cuda.is_available() else [0]) if smoke else worker_ranks(args.lanes_per_gpu)
    threads=1 if args.lanes_per_gpu>1 else 2
    pools=[ProcessPoolExecutor(1,mp_context=mp.get_context('spawn'),initializer=init_worker,initargs=(rank,threads)) for rank in ranks]
    try:
        schedule(rows,root,out,pools,smoke=smoke)
        freeze(rows,out)
    finally:
        for pool in pools: pool.shutdown(wait=True)
    # Release all training caches. Dense scoring gets a full GPU per worker.
    scoring=[ProcessPoolExecutor(1,mp_context=mp.get_context('spawn'),initializer=init_worker,
                                 initargs=(rank,)) for rank in ranks[:4]]
    try:
        schedule(rows,root,out,scoring,score=True,smoke=smoke)
    finally:
        for pool in scoring: pool.shutdown(wait=True)
    if not smoke:
        from .report import generate
        generate(out,MATRIX,False,figures=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',type=int,default=0,help='diagnostic steps, never counts toward formal rows')
    p.add_argument('--task',default='HX')
    p.add_argument('--models',nargs='+',default=['QPE','FNO'])
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--lanes-per-gpu',type=int,default=1,choices=range(1,9))
    p.add_argument('--imports',nargs='*',type=Path,default=[],help='Stopped Linux shard directories for a formal launch')
    args=p.parse_args()
    if args.imports and (args.smoke or args.check): p.error('imports require a formal launch')
    if args.smoke and args.lanes_per_gpu!=1: p.error('smoke diagnostics use one worker')
    if args.smoke<0 or (args.cpu and not args.smoke): p.error('invalid diagnostic flags')
    args.out.mkdir(parents=True,exist_ok=True)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
    with open(args.out/'coordinator.lock','a+b') as guard:
        if os.name=='posix':
            import fcntl
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        elif not args.smoke and not args.check: raise RuntimeError('formal runs require Linux')
        launch(args)


if __name__=='__main__': main()
