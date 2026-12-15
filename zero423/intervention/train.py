"""One sampler, two equal-work arms, alternating execution order per step."""
import time
from types import SimpleNamespace
import numpy as np
import torch
import engine
from engine import require, dump, digest, View, checkpoint
from intervention import spectral

ARMS = ('Direct', 'Paired')
AIR = ('AR','AG','AA')
LINEAR = ('RP','RW')
CFG = dict(width=64,batch=8,steps=5000,validate=500,lr=.001,chunk=4096,
           support=0,support_points=64,val_cases=0,bf16=False,queries=512)


def module(task):
    if task=='CH':
        from intervention import ch as m
    elif task in AIR:
        from intervention import air as m
    else:
        from intervention import fixed as m
    return m


def sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def fit_linear(data, path, task, seed, device):
    x,y,groups = spectral.source(data/task/'train.npz')
    require(len(set(groups))==len(groups)==1024, 'expected disjoint inputs')
    receipt=dict(info=dict(kind='fixed-domain forcing contrasts', probes=64),arms={})
    for arm in (ARMS if seed!=29 else ARMS[::-1]):
        sync(device)
        start=time.perf_counter()
        result=spectral.fit(x,y,seed,device,arm=='Paired')
        sync(device)
        seconds=time.perf_counter()-start
        f=path/(arm+'.pt')
        checkpoint(f,result)
        receipt['arms'][arm]=dict(parameters=result['rank'],steps=1,seconds=seconds,sha256=digest(f))
    return receipt


def fit(data, path, task, seed, device, cfg=None):
    args=SimpleNamespace(**(cfg or CFG))
    path.mkdir(exist_ok=True,parents=True)
    if task in LINEAR:
        return fit_linear(data,path,task,seed,device)
    tr=View(data,task,'train')
    va=View(data,task,'val',tr)
    m=module(task)
    engine.seed_all(seed)
    pairs=m.sampler(tr)
    if task in ('LDC','HX','LK'):
        pairs.info['validation']=m.audit_validation(va)
    rng=np.random.default_rng(seed)
    nets,opts,steps,logs,elapsed={},{},{},{},{}
    for arm in ARMS:
        engine.seed_all(seed)
        net=nets[arm]=m.build(tr,args.width,arm=='Paired').to(device)
        opt=opts[arm]=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1.e-4)
        steps[arm]=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=args.lr*.05)
        logs[arm]=[]
        elapsed[arm]=0.
    a,b=[n.state_dict() for n in nets.values()]
    require(a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a),'different initialization')
    start=time.perf_counter()
    best=dict.fromkeys(ARMS,np.inf)
    count=0
    last={}
    for i in range(1,args.steps+1):
        data_batch=pairs.batch(rng,args.batch,device)
        x,q,ctx,y=data_batch
        count+=y[...,3].numel() if task in AIR else y.numel()
        version=[u._version for u in (x,q,y)]
        sync(device)
        for arm in (ARMS if i%2 else ARMS[::-1]):
            t=time.perf_counter()
            net=nets[arm].train()
            opt=opts[arm]
            opt.zero_grad(set_to_none=True)
            loss=net.loss(*data_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            steps[arm].step()
            last[arm]=float(loss.detach())
            sync(device)
            elapsed[arm]+=time.perf_counter()-t
            require(np.isfinite(last[arm]), 'nonfinite loss')
        require(version==[u._version for u in (x,q,y)],'mutated shared batch')
        if i%args.validate and i!=args.steps:
            continue
        for arm in ARMS:
            with torch.random.fork_rng(devices=[device.index] if device.type=='cuda' else []):
                torch.manual_seed(seed+11)
                result=engine.evaluate(nets[arm],tr,va,args,device,seed)
            score=(result['physical_rmse'][3]/tr.ys[3] if task in AIR else result['error'])
            require(np.isfinite(score),'nonfinite validation error')
            logs[arm].append(dict(step=i,loss=last[arm],val=float(score)))
            if score<best[arm]:
                checkpoint(path/(arm+'.pt'),nets[arm].state_dict())
                best[arm]=float(score)
        dump(path/'progress.json',dict(step=i,steps=args.steps,seconds=time.perf_counter()-start,best=best))
    result=dict(info=pairs.info,arms={},labels_per_arm=count,identical_initial_state=True,
                shared_batch=True,wall_seconds=time.perf_counter()-start)
    for name,net in nets.items():
        result['arms'][name]=dict(parameters=sum(p.numel() for p in net.parameters()),steps=args.steps,
              seconds=elapsed[name],history=logs[name],sha256=digest(path/(name+'.pt')))
    return result
