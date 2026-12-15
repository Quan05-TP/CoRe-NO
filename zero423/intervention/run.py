"""Freeze every paired fit before test access. Use four GPUs on one host."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'

import sys
import time
import traceback
import zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing as mp
import torch
import numpy as np
import engine
from engine import load, dump, require, digest
from universal.run import initialize, init_worker, verify, SEEDS, OLD
from universal import blind
from intervention.train import fit, CFG, LINEAR
from intervention.score import score

TASKS=('CH','AR','AG','AA','LK','HX','LDC')+LINEAR
PRIOR='75f00afb4352fbe5fbc27d0dccd864af67413f1989c97b056f4856b2e1cb61bf'


def fresh(smoke=False):
    require(not smoke, 'production case list only')
    return [(f'test-{name}-blind-{start+i}',start+i)
            for name,start in [('id',9815000),('ood',9825000)] for i in range(16)]


def inputs(old,manifest,testing):
    verify(old,manifest,testing)
    for task in LINEAR:
        src=old/'data'/task
        p=src/'provenance.json'
        require(digest(p)==manifest['data'][task], 'RPB manifest')
        part='test' if testing else 'train'
        require(digest(src/(part+'.npz'))==load(p)['splits'][part]['sha256'], 'changed RPB data')


def work(old,prior,root,phase,name):
    i=torch.cuda.current_device()
    device=torch.device('cuda',i)
    if phase=='generate':
        blind._cases=fresh
        return blind.worker(root,i,device)
    task,seed=name.split('-')
    seed=int(seed)
    engine.seed_all(seed)
    target=root/(phase+'-'+name+'.json')
    if target.exists():
        return
    torch.cuda.reset_peak_memory_stats(i)
    if phase=='fit':
        rec=fit(old/'data',root/'runs'/name,task,seed,device)
        rec.update(device=i,peak_bytes=torch.cuda.max_memory_allocated(i))
        dump(target,rec)
    else:
        frozen=load(root/'freeze.json')['models'][name]
        dump(target,score(old,prior,root,task,seed,frozen,device))


def run(old,prior,root):
    start=time.monotonic()
    root.mkdir(parents=True,exist_ok=True)
    require(all(v.resolve()!=root.resolve() and v.resolve() not in root.resolve().parents
                for v in (old,prior)), 'separate output path required')
    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    require(len(devices)==4 and all('A800' in d for d in devices),'four A800s required')
    require(digest(prior/'freeze.json')==PRIOR and digest(old/'results/manifest.json')==OLD,'wrong history')
    require(digest(prior/'design.json')==load(prior/'freeze.json')['design'],'prior design')
    base=Path(__file__).resolve().parents[1]
    source={f.relative_to(base).as_posix():digest(f) for d in (base,base/'cht',base/'universal',
                base/'followup',base/'intervention') for f in d.glob('*.py') if not f.name.startswith('test_')}
    for k,p in load(prior/'design.json')['source'].items():
        require(source[k]==p,'prior code has changed '+k)
    design=dict(devices=devices,old=OLD,prior=PRIOR,source=source,config=CFG,seeds=list(SEEDS),
                tasks=list(TASKS),families=[n for n,_ in fresh()],torch=str(torch.__version__),
                numpy=str(np.__version__), primary='CH test full-field and command-difference vs Direct',
                secondary='7 original split types vs equal-work direct arms, reference checks, two sparse RPB diagnostics')
    initialize(root/'design.json',design)
    manifest=load(old/'results/manifest.json')
    def state(phase,n=0,total=0,active=None):
        record=dict(phase=phase,done=n,total=total,elapsed=round(time.monotonic()-start,1),
                    time=time.time(),active=active or {})
        dump(root/'state.json',record)
        print(phase,n,total,record['elapsed'],active or '',flush=True)
    state('verify')
    inputs(old,manifest,False)
    order=[f'{t}-{s}' for s in SEEDS for t in TASKS]
    workers=[ProcessPoolExecutor(1,mp_context=mp.get_context('spawn'),initializer=init_worker,initargs=(i,))
             for i in range(4)]
    def schedule(phase,names):
        queue=iter(names)
        active={}
        def advance(i):
            item=next(queue,None)
            if item is not None:
                active[workers[i].submit(work,old,prior,root,phase,item)]=(i,item)
        for i in range(4):
            advance(i)
        done=0
        while active:
            state(phase,done,len(names),{str(i):n for i,n in active.values()})
            for f in wait(active,return_when=FIRST_COMPLETED)[0]:
                i,_=active.pop(f)
                f.result()
                done+=1
                advance(i)
        state(phase,done,len(names))
    try:
        schedule('fit',order)
        initialize(root/'freeze.json',dict(design=digest(root/'design.json'),
                   models={k:load(root/('fit-'+k+'.json')) for k in order}))
        print('freeze',digest(root/'freeze.json'),flush=True)
        blind._cases=fresh
        data=root/'blind-data/CH'
        if not data.exists():
            schedule('generate',list('0123'))
            blind.merge(root)
        provenance=load(data/'provenance.json')
        require(list(provenance['family_records'])==design['families'],'incorrect fresh cohort')
        for key,row in provenance['splits'].items():
            require(digest(data/(key+'.npz'))==row['sha256'],'changed thermal data')
        state('verify_test')
        inputs(old,manifest,True)
        schedule('score',[f'{t}-{s}' for t in TASKS for s in SEEDS])
    finally:
        for w in workers:
            w.shutdown(wait=True)
    state('complete',len(order),len(order))
    def pack(file):
        with zipfile.ZipFile(file,'w',zipfile.ZIP_DEFLATED) as z:
            for n in ['design','freeze','state']+['score-'+k for k in order]:
                z.write(root/(n+'.json'),n+'.json')
            z.write(data/'provenance.json','provenance.json')
    engine.atomic(root/'results.zip',pack)
    print('complete',digest(root/'results.zip'),flush=True)


if __name__=='__main__':
    old,prior,root=map(Path,sys.argv[1:])
    try:
        run(old,prior,root)
    except BaseException:
        detail=traceback.format_exc()
        print(detail,flush=True)
        if root.is_dir():
            dump(root/'state.json',dict(phase='error',detail=detail[-1400:]))
        raise
