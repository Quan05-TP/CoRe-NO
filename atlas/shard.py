"""Portable pre-freeze workers. Assign entire tasks to one host, including controls.
Do not open the test split. Merge receipts via the coordinator before any scoring.
"""
import argparse
import hashlib
import fcntl
import json
from pathlib import Path
import time
import os
import platform
import sys
from .run import manifest,digest,HERE,MATRIX,init_worker
from .episodes import domains,TASKS
from .train import fit,write


def inputs(root,task):
    if task in ('LDC','HX','Lake'):
        # These releases have no scipy dependency; verify the frozen sample inventory directly.
        folder=root/task
        cert=json.loads((folder/'provenance.json').read_text())
        expected={'HX':[1082,154,310],'LDC':[3159,790,988],'Lake':[491,361,748]}[task]
        if cert.get('task')!=task: raise ValueError(task)
        for split,n in zip(('train','val','test'),expected):
            pins=cert['samples_sha256'][split]
            files=sorted((folder/split).glob('*.npz'))
            if len(files)!=n or len(pins)!=n or any(digest(f)!=pins.get(f.name) for f in files):
                raise ValueError('incomplete '+task)
        print('CHECK',task,expected,flush=True)
        return digest(folder/'provenance.json')
    if task in ('Darcy','Transport'):
        from .twins import verify
    else:
        from .public import verify
    print('CHECK',task,verify(root/task),flush=True)
    return digest(root/task/'provenance.json')


def training_hash():
    files=[HERE/name for name in ('train.py','episodes.py','qpe.py','baseline_experts.py','baseline_operators.py','baselines.py','twins.py')]
    files+=list((HERE.parent/'zero423').rglob('*.py'))
    return {f.relative_to(HERE.parent).as_posix():
            hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in files}


def work(a):
    import torch
    from . import run
    if torch.cuda.device_count()!=1: raise RuntimeError('assign exactly one visible GPU per shard')
    init_worker(0)
    out=a.out
    for d in ['state','done','weights','scored','scores','failure']: (out/d).mkdir(exist_ok=True)
    gpu=torch.cuda.get_device_name(0)
    rows=[r for r in manifest() if r['task'] in a.tasks]
    if not rows: raise ValueError('empty shard')
    stamp=dict(gpu=gpu,torch=str(torch.__version__),python=platform.python_version(),
               cuda=torch.version.cuda,matrix=digest(MATRIX),code=training_hash(),tasks=a.tasks)
    print('GPU',gpu,torch.__version__,'fits',len(rows),flush=True)
    lock=out/'shard.json'
    if lock.exists() and json.loads(lock.read_text())!=stamp: raise RuntimeError('shard changed')
    write(stamp,lock)
    ready={}
    done=set()
    skipped=set()
    waiting_since=None
    # Preflight one task at a time; finish its tuning grid before main fits.
    rows.sort(key=lambda r:(a.tasks.index(r['task']),r['stage']!='tune',r['track']!='single',r['model']!='QPE'))
    for r in rows:
        key=r['id']
        p=out/'done'/(key+'.json')
        if p.exists():
            rec=json.loads(p.read_text())
            if rec['smoke'] or digest(out/'weights'/(key+'.pt'))!=rec['sha256']:
                raise ValueError('invalid receipt '+key)
            done.add(key)
    while len(done)<len(rows):
        chosen=None
        for row in rows:
            key,t=row['id'],row['task']
            if key in done or key in skipped: continue
            if not all(d in done for d in row['depends_on'].split('|') if d): continue
            if t not in ready:
                if not (a.root/t/'provenance.json').exists(): continue
                h=inputs(a.root,t)
                pin=out/(t+'.pin')
                if pin.exists() and pin.read_text()!=h: raise ValueError('changed task '+t)
                pin.write_text(h)
                ready[t]=h
            chosen=row
            break
        if chosen is None:
            if waiting_since is None: waiting_since=time.time()
            write(dict(done=len(done),waiting=True,failed=sorted(skipped),total=len(rows)),out/'progress.json')
            if time.time()-waiting_since>a.idle_minutes*60: return 75
            time.sleep(30)
            continue
        waiting_since=None
        key=chosen['id']
        print('START',key,time.time(),flush=True)
        write(dict(done=len(done),total=len(rows),active=key,start=time.time(),failed=sorted(skipped)),out/'progress.json')
        try:
            result=fit(chosen,a.root,out,run.DEVICE)
        except (ArithmeticError,RuntimeError,ValueError) as e:
            import traceback
            traceback.print_exc()
            write(dict(error=str(e),id=key),out/'failure'/(key+'.json'))
            skipped.add(key)
            torch.cuda.empty_cache()
            if len(skipped)>=3: raise
            continue
        done.add(key)
        print('DONE',len(done),result,flush=True)
    write(dict(done=len(done),total=len(rows),waiting=False),out/'progress.json')
    return 0


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tasks',nargs='+',required=True,choices=TASKS)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--idle-minutes',type=float,default=20)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    with open(a.out/'coordinator.lock','a+b') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return work(a)


if __name__=='__main__': sys.exit(main())
