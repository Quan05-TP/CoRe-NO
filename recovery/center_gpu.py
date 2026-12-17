"""Single-device 16-reference follow-up to Atlas, outside the frozen packages."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import random
import time
import os

import numpy as np
import torch

from atlas import train, run, episodes

SEEDS = (13,29,47,71,101)
TASKS = ('HX','LDC')
MODELS = ('FNO','CNO','DeepONet','GINO','Transolver','GlobalGaussian','QPE','NoCompression')
MODES = ('updates','clock')
STEPS = 2000
SECONDS = 90
PIN = 'bb15ace8168d308ab57f1b43a5799096f8e8d63541e85d7f9ddbdbef9e6df2f6'
DEV = torch.device('cuda:0')


def check(ok,why):
    if not ok:
        raise ValueError(why)


def policy(plan, root, out):
    check(run.digest(plan)==PIN,'reference plan')
    data = json.loads(plan.read_bytes())
    check(data['seeds']==list(SEEDS) and run.digest(run.MATRIX)==data['matrix_sha256'],'matrix')
    for task in TASKS:
        v = json.loads((root/task/'provenance.json').read_bytes())
        check(v['prior_sha256']==data['tasks'][task]['provenance_sha256'],'source')
    config = dict(plan=PIN,code=run.digest(Path(__file__)),tasks=list(TASKS),models=list(MODELS),
                  torch=str(torch.__version__),cuda=torch.version.cuda,seconds=SECONDS,steps=STEPS,
                  seeds=list(SEEDS),budget=list(MODES),batch=8,refs=16,lr=.0003,
                  atlas={str(p.relative_to(run.HERE.parent)):run.digest(p) for name in ('atlas','zero423')
                         for p in (run.HERE.parent/name).rglob('*.py')})
    out.mkdir(exist_ok=True)
    raw=json.dumps(config,sort_keys=True,indent=2).encode()
    path=out/'policy.json'
    if not path.exists():
        tmp=out/('policy-'+os.urandom(8).hex()+'.tmp')
        tmp.write_bytes(raw)
        try:
            os.link(tmp,path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    check(path.read_bytes()==raw,'policy drift')
    return data


def refs(root,task,plan,seed):
    spec=plan['tasks'][task]
    d=spec['references'][SEEDS.index(seed)]
    check(d['seed']==seed and len(set(d['indices']))==16,'reference ids')
    train_rows=episodes.Cases(root,task,'train')
    rows=[train_rows[int(i)] for i in d['indices']]
    groups=[str(r['group']) for r in rows]
    h=hashlib.sha256((json.dumps(groups,sort_keys=True,indent=2)+'\n').encode()).hexdigest()
    check(h==d['groups_sha256'],'reference group mismatch')
    for r in rows:
        check(not r['sy'].size and not r['sx'].size and (np.max(abs(r['q']-.5),1)>np.sqrt(.2)/2).all(),'outside only')
    return rows,episodes.scales(rows)


def build(t,m):
    row=dict(model=m,task=t,track='ablate' if m=='NoCompression' else 'single')
    return train.build(row,'B',None,DEV)


def minibatch(packed, ix):
    b,y,sy=packed
    m=sy[ix]
    return {k:v[ix] for k,v in b.items()},y[ix],m,episodes.uniform(m),episodes.uniform(m)


def lr(frac):
    return 3.e-4*min(1.,max(.01,frac/.05))*(.5+.5*math.cos(math.pi*max(0.,min(1.,(frac-.05)/.95))))


def key(t,m,seed,budget):
    return f'{t}.{m}.{seed}.{budget}'


def fit(t,m,seed,budget,packed,out,start_by):
    k=key(t,m,seed,budget)
    target=out/(k+'.pt')
    receipt=out/(k+'.json')
    if receipt.exists():
        old=json.loads(receipt.read_bytes())
        check(old['key']==k and run.digest(target)==old['weight'],'checkpoint changed')
        return
    check(not target.exists() and not (out/'freeze.json').exists(),'partial output or frozen')
    train.seed_all(seed)
    gen=np.random.default_rng([seed,811])
    model=build(t,m).train()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0003,weight_decay=.01)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    step=0
    while True:
        elapsed=time.monotonic()-start
        frac=step/STEPS if budget=='updates' else elapsed/SECONDS
        if frac>=1.:
            break
        if step%25==0:
            check(time.time()<start_by,'reserved time for primary scoring')
        for group in opt.param_groups:
            group['lr']=lr(frac)
        ix=torch.as_tensor(gen.integers(16,size=8),device=DEV)
        opt.zero_grad(set_to_none=True)
        loss=train.loss_on(model,minibatch(packed,ix))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        step+=1
    elapsed=time.monotonic()-start
    # A continuous likelihood density can exceed one. Its negative log
    # can therefore be negative even for a completely finite fit.
    check(step>0 and math.isfinite(float(loss.detach().cpu())) and
          all(torch.isfinite(p).all().item() for p in params),'invalid fit')
    train.save(dict(key=k,state=model.state_dict()),target)
    rec=dict(key=k,steps=step,seconds=elapsed,params=sum(p.numel() for p in params),
             loss=float(loss.detach().cpu()),weight=run.digest(target),peak=torch.cuda.max_memory_allocated())
    train.write(rec,receipt)
    print(k,step,round(elapsed,2),flush=True)


def fit_seed(a,plan):
    import fcntl
    with (a.out/f'worker{a.seed}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not (a.out/'freeze.json').exists(),'already frozen')
        packs={t:episodes.pack(*refs(a.root,t,plan,a.seed),episodes.support([]),DEV) for t in TASKS}
        jobs=[(t,m,b) for t in TASKS for m in MODELS for b in MODES]
        random.Random(a.seed).shuffle(jobs)
        print('schedule',a.seed,len(jobs),flush=True)
        for t,m,b in jobs:
            fit(t,m,a.seed,b,packs[t],a.out,a.until)
        print('complete',a.seed,flush=True)


def freeze(out):
    records={}
    for s in SEEDS:
        for t in TASKS:
            for m in MODELS:
                for b in MODES:
                    k=key(t,m,s,b)
                    d=json.loads((out/(k+'.json')).read_bytes())
                    check(d['key']==k and d['weight']==run.digest(out/(k+'.pt')),'bad fit '+k)
                    check(d['steps']==STEPS if b=='updates' else SECONDS<=d['seconds']<SECONDS+3,'budget '+k)
                    records[k]=d
    payload=dict(policy=run.digest(out/'policy.json'),records=records)
    dest=out/'freeze.json'
    if dest.exists():
        check(json.loads(dest.read_bytes())==payload,'changed freeze')
    else:
        train.write(payload,dest)
    print('frozen',len(records),run.digest(dest))
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['check','fit','freeze'])
    p.add_argument('--root',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,default=Path('center16b'))
    p.add_argument('--plan',type=Path,default=Path('center_plan.json'))
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--until',type=float,default=0.)
    a=p.parse_args()
    plan=policy(a.plan,a.root,a.out)
    if a.action=='check':
        for s in SEEDS:
            for t in TASKS:
                rows,stats=refs(a.root,t,plan,s)
                check(len(rows)==16,'references')
        print('all reference groups match',run.digest(a.out/'policy.json'))
    elif a.action=='freeze':
        freeze(a.out)
    else:
        check(a.seed in SEEDS and a.until>time.time(),'seed or deadline')
        check(torch.cuda.device_count()==1 and 'A800' in torch.cuda.get_device_name(0),'one A800 per seed')
        run.init_worker(0,1)
        fit_seed(a,plan)


if __name__=='__main__':
    main()
