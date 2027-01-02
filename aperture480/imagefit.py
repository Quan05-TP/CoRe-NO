"""Paired OADAT image fits. No test inputs or test labels in this program."""
from pathlib import Path
import sys,time,os,json,hashlib,math
import numpy as np
import torch
from restoration import Image,context
from stage import put,sha
from sources import check

def tick():
    torch.cuda.synchronize()
    return time.perf_counter()

def get(folder,field,deadline):
    marker=folder/(field+'.json')
    while not marker.exists():
        if time.monotonic()>=deadline:raise TimeoutError(marker)
        time.sleep(4)
    meta=json.loads(marker.read_bytes())
    p=folder/(field+'.npy')
    assert meta['sha256']==sha(p)
    x=np.load(p,mmap_mode='c')
    assert list(x.shape)==meta['shape']
    return torch.from_numpy(x).cuda(),meta['sha256']

def load(root,task,early,deadline):
    data=[]
    hashes=[]
    for split in ('train','val'):
        for field in ('sparse','dense'):
            if early:
                p=root/'preview'/task/(field+'.npy')
                x=np.load(p,mmap_mode='c')
                data.append(torch.from_numpy(x[:2048]if split=='train' else x[2048:]).cuda())
                hashes.append(sha(p))
            else:
                x,h=get(root/'cache'/task/split,field,deadline)
                data.append(x)
                hashes.append(h)
    return data,hashes

def store(p,model):
    tmp=p.with_suffix('.tmp')
    torch.save({k:v.detach().cpu()for k,v in model.state_dict().items()},tmp)
    os.replace(tmp,p)
    return sha(p)

@torch.no_grad()
def validate(model,name,x,y,xv,yv,seed,batch):
    model.eval()
    pred=[]
    t=tick()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(xv),batch):
            ids=torch.arange(i,min(i+batch,len(xv)),device=x.device)
            ctx=context(x,y,ids,seed,len(x),False) if name=='omni' else None
            pred.append(model(xv[ids,None],ctx)[:,0])
    pred=torch.cat(pred)
    elapsed=tick()-t
    assert torch.isfinite(pred).all()
    rmse=(pred-yv).square().mean((1,2)).sqrt()
    return pred,rmse,elapsed

def run(root,task,name,slot,seed,seconds=0,steps=0,batch=16,early=False,lr=None,recipe='mse',wait=18000,
        charge_setup=False):
    request=seconds
    if charge_setup:assert seconds>0 and not steps
    assert bool(seconds)^bool(steps)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    parent=root.parent
    if name=='omni':
        check(parent/'upstream','omni')
        sys.path.insert(0,str(parent/'upstream'/'omni'))
    label=f'{task}_{name}_{recipe}_{seed}'
    info=root/(label+'.json')
    dst=root/(label+'.pt')
    predfile=root/(label+'.npz')
    if info.exists():
        r=json.loads(info.read_bytes())
        assert sha(dst)==r['weights'] and sha(predfile)==r['outputs']
        assert r['seconds']==seconds and r['limit']==steps and r['batch']==batch
        assert r.get('charge_setup',False)==charge_setup
        return
    t0=tick()
    print('loading',label,time.time(),flush=True)
    data,source=load(parent,task,early,time.monotonic()+wait)
    x,y,xv,yv=data
    assert x.shape==y.shape and xv.shape==yv.shape
    torch.manual_seed(seed)
    model=Image(name).cuda().to(memory_format=torch.channels_last)
    rng=torch.Generator(device=x.device).manual_seed(71*seed+1733)
    nparam=sum(p.numel()for p in model.parameters())
    base=lr or (.00032 if name in ('omni','unet') else .00058)
    opt=torch.optim.AdamW(model.parameters(),lr=base,weight_decay=.0005,betas=(.9,.98),foreach=True)
    torch.cuda.reset_peak_memory_stats()
    t=tick()
    j=0
    elapsed=0.
    print('start',label,tuple(x.shape),nparam,t-t0,flush=True)
    if charge_setup:
        seconds=request-(t-t0)
        assert seconds>5,(request,t-t0)
    while True:
        j+=1
        ids=torch.randint(len(x),(batch,),generator=rng,device=x.device)
        ctx=context(x,y,ids,seed,len(x)) if name=='omni' else None
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(x[ids,None],ctx)[:,0]
        e=pred-y[ids]
        loss=e.square().mean()
        if recipe=='mix':loss=loss+.003*e.abs().mean()
        if recipe=='edge':
            loss=loss+.12*((e[:,1:]-e[:,:-1]).square().mean()+(e[:,:,1:]-e[:,:,:-1]).square().mean())
        if recipe=='relative':loss=e.square().mean((1,2)).sqrt().mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.25)
        frac=j/steps if steps else elapsed/seconds
        opt.param_groups[0]['lr']=base*min(1.,.06+j/320.)*(.516+.484*math.cos(math.pi*frac))
        opt.step()
        if j==1 or j%20==0 or (seconds and elapsed>=seconds-5.) or j==steps:
            elapsed=tick()-t
            if j==1 or j%1000==0:
                assert torch.isfinite(loss) and torch.isfinite(norm)
                print('step',label,j,round(elapsed,2),round(float(e.square().mean().sqrt()),7),flush=True)
            if (seconds and elapsed>=seconds)or(steps and j>=steps):break
    assert torch.isfinite(norm)and torch.isfinite(loss)
    pred,rmse,secs=validate(model,name,x,y,xv,yv,seed,batch)
    weights=store(dst,model)
    with predfile.open('xb') as f:np.savez(f,pred=pred.cpu().numpy(),rmse=rmse.cpu().numpy())
    rec=dict(seed=seed,task=task,method=name,recipe=recipe,early=early,slot=slot,seconds=request,limit=steps,
        charge_setup=charge_setup,fit_limit=seconds,
        batch=batch,source=source,lr=base,train=elapsed,setup_including_wait=t-t0,inference=secs,
        steps=j,peak=torch.cuda.max_memory_allocated(),parameters=nparam,rmse=float(rmse.mean()),
        weights=weights,outputs=sha(predfile))
    put(info,rec)
    print('done',label,j,elapsed,rec['rmse'],weights,flush=True)

if __name__=='__main__':
    directory,i=Path(sys.argv[1]),int(sys.argv[2])
    task='sv'if i<4 else 'sm'
    mode=sys.argv[3]
    if mode=='comparison':
        name=['deep','deep','deep','deep'][i%4]
        recipe=['mse','mix','edge','relative'][i%4]
        run(directory,task,name,i,16841,seconds=600,recipe=recipe,early=True)
    elif mode=='validation':
        name=['deep','res','naf','omni'][i%4]
        run(directory,task,name,i,61027,seconds=780,early=False)
    else:raise ValueError(mode)
