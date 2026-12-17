"""Complete the public-system comparisons with eight fixed GPU shards.

This scheduler uses a separate directory per task. Unlike the rectangular
studies, each system has its own set of applicable controls. Every slot
runs the same command with a different slot index and one visible GPU.
"""
from __future__ import annotations
from argparse import ArgumentParser, Namespace
from pathlib import Path
import os
import time
import json
import traceback

import torch
from . import runner, data, queue, public_replay as replay
from .audit import require


def design():
    plan={}
    for t in replay.TASKS:
        arms=[*runner.PREVIOUS,*replay.EXPERTS[t]]
        arms+=[arm for arm in replay.EXTRA[t] if arm in (*runner.FLOWS,*runner.TRACES,*runner.WEAK)]
        plan[t]=arms
    return plan


def schedule(plan):
    # Three disjoint repeats per GPU of the eight new specialists. Rotate
    # the other trained heads so each host processes both fluid geometries.
    analytic=set((*runner.TRACES,*runner.WEAK,'FlowPotential','FlowRidge'))
    jobs=[[] for _ in range(8)]
    for mode in (False,True):
        pairs=[(t,a) for t in plan for a in plan[t] if (a in analytic)==mode]
        for i,seed in enumerate(replay.SEEDS):
            for j,(t,arm) in enumerate(pairs):
                slot=(j+i*5)%8
                jobs[slot].append((t,arm,seed))
    for shard in jobs:
        shard.sort(key=lambda r:(list(plan).index(r[0]),r[2]))
    return jobs


def setup(args,t,arms):
    spec=Namespace(root=args.root,out=args.out,slot=args.slot,tasks=[t],
                   arms=arms,seeds=replay.SEEDS,batch=16,matched=200,seconds=30.,
                   train_count=512,val_count=96,max_steps=None,save_weights=True)
    doc=queue.plan(spec)
    for f in ('extension_queue.py','public_replay.py'):
        doc['code'][f]=queue.sha(Path(__file__).with_name(f))
    root=Path(args.out)/t
    for sub in ('panel','failure','worker','weights'):
        (root/sub).mkdir(parents=True,exist_ok=True)
    path=root/'policy.json'
    if not path.exists():
        queue.write(path,doc)
    require(json.loads(path.read_bytes())==doc,'different settings')
    return root


def verify(args,plan):
    pins={}
    for t,arms in plan.items():
        root=Path(args.out)/t
        panel=json.loads((root/'panel'/(t+'.json')).read_bytes())
        checks={}
        for arm in arms:
            for s in replay.SEEDS:
                key=f'{t}.{arm}.{s}'
                f=root/(key+'.json')
                r=json.loads(f.read_bytes())
                require((r['task'],r['arm'],r['seed'])==(t,arm,s) and r['meta']==panel,'unpaired '+key)
                require(queue.sha(root/'weights'/(key+'.pt'))==r['sha256'],'weight mismatch '+key)
                checks[key]=queue.sha(f)
        require(not list((root/'failure').glob('*.json')),'open failure')
        file=root/'complete.json'
        if not file.exists():
            queue.write(file,dict(at=time.time(),policy=queue.sha(root/'policy.json'),receipts=checks))
        require(json.loads(file.read_bytes())['receipts']==checks,'receipts changed')
        pins[t]=queue.sha(file)
    queue.write(Path(args.out)/'complete.json',dict(at=time.time(),tasks=pins))


def run(args):
    require(0<=args.slot<8 and torch.cuda.device_count()==1,'one GPU per slot')
    plan=design()
    folders={t:setup(args,t,arms) for t,arms in plan.items()}
    log=Path(args.out)/(str(args.slot)+'.json')
    queue.warmup('cuda')
    active=None
    for t,arm,seed in schedule(plan)[args.slot]:
        root=folders[t]
        key=f'{t}.{arm}.{seed}'
        if (root/(key+'.json')).exists():
            continue
        queue.write(log,dict(key=key,at=time.time(),stage='loading'))
        try:
            if t!=active:
                train,val,meta=data.get_data(args.root,t,'cuda',train_count=512,val_count=96,
                                 validation='center' if t in data.CENTERS else 'auto')
                p=root/'panel'/(t+'.json')
                if not p.exists():
                    queue.write(p,meta)
                require(json.loads(p.read_bytes())==meta,'changed data')
                active=t
            queue.write(log,dict(key=key,at=time.time(),stage='fitting'))
            z,m=runner.run(train,val,t,arm,seed,30.,batch=16,matched=200)
            runner.save(root,dict(z,meta=meta,slot=args.slot),m)
            del m
        except Exception as e:
            traceback.print_exc()
            queue.write(root/'failure'/(key+'.json'),dict(key=key,at=time.time(),why=str(e)[-500:]))
            if 'CUDA error' in str(e):
                raise
    queue.write(log,dict(at=time.time(),stage='drained'))
    if args.slot==0:
        deadline=time.time()+3600
        while any(not (Path(args.out)/(str(i)+'.json')).exists() or
                  json.loads((Path(args.out)/(str(i)+'.json')).read_bytes())['stage']!='drained'
                  for i in range(8)):
            require(time.time()<deadline,'unfinished shard')
            time.sleep(3)
        verify(args,plan)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--slot',required=True,type=int)
    run(p.parse_args())
