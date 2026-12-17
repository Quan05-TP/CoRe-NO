"""Linux multi-host runner. Use one process per visible GPU with shared storage.

Exactly eight disjoint static shards assign each model once. Each worker keeps its
last task in memory. No gradient accumulation or other compute jobs share
the assigned device. Queue metadata and artifacts live outside the dataset.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import uuid

import torch
from . import data,runner

ORDER=('HX','LDC','PO','CY','EL','AR','Coated','Pulse','Transport','Darcy','Lake')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,obj):
    tmp=p.with_suffix('.'+uuid.uuid4().hex)
    tmp.write_text(json.dumps(obj,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(p)


@contextmanager
def locked(p,wait=False):
    with p.open('a+b') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True


def plan(args):
    from atlas import train,episodes,baseline_operators,qpe,baseline_experts
    from zero423 import baselines
    src=Path(__file__).parent
    code={p+'.py':sha(src/(p+'.py')) for p in ('data','synthetic','runner','response','kernel','queue',
                                                'lift','mesh','propagate','experts','variational',
                                                'continuity','flow')}
    priors=('__init__','geometry_response','shared_center','continuation','hxldc_operator',
            'patches','external','kernel')
    prior_files={p+'.py':sha(src.parent/'fieldcv'/(p+'.py')) for p in priors}
    for m in (train,episodes,baseline_operators,baselines,qpe,baseline_experts):
        code[m.__name__]=sha(Path(m.__file__))
    spec={k:v for k,v in vars(args).items() if k not in ('root','out','slot')}
    spec.update(code=code,priors=prior_files,torch=str(torch.__version__),cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),split='val',data_seed=data.DATA_SEED)
    return spec


def warmup(device):
    # Initialize optimizer, Cholesky and FFT kernels without using a real panel.
    u=torch.randn(32,64,device=device,requires_grad=True)
    opt=torch.optim.AdamW([u])
    for _ in range(4):
        opt.zero_grad()
        g=u@u.T
        f=torch.fft.rfft2(g)
        loss=f.abs().mean()
        loss.backward()
        opt.step()
        torch.linalg.cholesky(g.detach().double()+torch.eye(32,device=device))
    torch.cuda.synchronize()


def worker(args):
    assert torch.cuda.device_count()==1 and 0<=args.slot<8
    device=torch.device('cuda')
    root=Path(args.out)
    for folder in ('locks','failure','worker','panel'):
        (root/folder).mkdir(exist_ok=True,parents=True)
    log=root/'worker'/(str(args.slot)+'.json')
    def status(stage,**kw):
        write(log,dict(at=time.time(),stage=stage,**kw))
    spec=plan(args)
    with locked(root/'policy.lock',True):
        policy=root/'policy.json'
        if not policy.exists():
            write(policy,spec)
        if json.loads(policy.read_bytes())!=spec:
            raise RuntimeError('queue settings or code changed')
    status('warmup')
    warmup(device)
    jobs=[]
    for i,seed in enumerate(args.seeds):
        for j,task in enumerate(args.tasks):
            # Rotate arm order so kernel initialization does not always hit one arm.
            k=(i*5+j*3)%len(args.arms)
            for arm in args.arms[k:]+args.arms[:k]:
                jobs.append((task,arm,seed,f'{task}.{arm}.{seed}'))
    active=None
    while True:
        claimed=False
        for task,arm,seed,key in jobs[args.slot::8]:
            receipt=root/(key+'.json')
            error=root/'failure'/(key+'.json')
            if receipt.exists() or error.exists():
                continue
            with locked(root/'locks'/key) as ok:
                if not ok or receipt.exists() or error.exists():
                    continue
                claimed=True
                status('loading' if active!=task else 'fitting',key=key)
                print(time.time(),'start',key,flush=True)
                try:
                    if active!=task:
                        train,val,meta=data.get_data(args.root,task,device,
                            train_count=args.train_count,val_count=args.val_count,
                            validation='center' if task in data.CENTERS else 'auto')
                        with locked(root/'locks'/task,True):
                            p=root/'panel'/(task+'.json')
                            if not p.exists():
                                write(p,meta)
                            if json.loads(p.read_bytes())!=meta:
                                raise ValueError('panel changed')
                        active=task
                    status('fitting',key=key)
                    r,m=runner.run(train,val,task,arm,seed,args.seconds,args.batch,
                                   matched=args.matched,max_steps=args.max_steps)
                    runner.save(root,dict(r,meta=meta,slot=args.slot),
                                m if args.save_weights or task in data.SYNTHETIC else None)
                    del m
                except Exception as exc:
                    traceback.print_exc()
                    write(error,dict(key=key,at=time.time(),why=str(exc)[-500:],slot=args.slot))
                    if 'CUDA error' in str(exc) or len(list((root/'failure').glob('*.json')))>=4:
                        status('error',key=key)
                        raise
                break
        if not claimed:
            break
    status('drained')
    if args.slot != 0:
        return
    deadline=time.time()+3600
    while not all((root/(k+'.json')).exists() for *_,k in jobs):
        if list((root/'failure').glob('*.json')):
            raise RuntimeError('incomplete queue, see failure directory')
        if time.time()>deadline:
            raise RuntimeError('missing shard')
        time.sleep(3)
    with locked(root/'finish.lock',True):
        if not (root/'complete.json').exists() and all((root/(k+'.json')).exists() for *_,k in jobs):
            hashes={k:sha(root/(k+'.json')) for *_,k in jobs}
            for task,arm,seed,key in jobs:
                r=json.loads((root/(key+'.json')).read_bytes())
                assert (r['task'],r['arm'],r['seed'])==(task,arm,seed)
                assert r['meta']==json.loads((root/'panel'/(task+'.json')).read_bytes())
                if 'sha256' in r:
                    assert r['sha256']==sha(root/'weights'/(key+'.pt'))
            write(root/'complete.json',dict(at=time.time(),policy=sha(policy),receipts=hashes))
    print('worker drained',args.slot,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--slot',type=int,required=True)
    p.add_argument('--arms',choices=runner.ARMS,nargs='+',default=list(runner.DEFAULT))
    p.add_argument('--tasks',choices=data.TASKS,nargs='+',default=list(ORDER))
    p.add_argument('--seeds',nargs='+',type=int,default=[13,29,47])
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--matched',type=int,default=200)
    p.add_argument('--train-count',type=int,default=512)
    p.add_argument('--val-count',type=int,default=96)
    p.add_argument('--seconds',type=float,default=30)
    p.add_argument('--max-steps',type=int)
    p.add_argument('--save-weights',action='store_true')
    args=p.parse_args()
    for values in (args.tasks,args.seeds,args.arms):
        if len(set(values))!=len(values):
            raise ValueError('duplicate assignment')
    worker(args)


if __name__=='__main__':
    main()
