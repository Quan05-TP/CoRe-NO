"""Fit equal-capacity controls on a shared, fixed waveform experiment."""
from pathlib import Path
import sys,time,json,os,math
import numpy as np
import torch
from stage import put,sha
from banks513 import setting,CHANNELS,SIZES,REGIMES
from structure514 import Structure,objectives,input_keys
from assessment514 import summary
from spectral import tick

def targets(home,task,split):
    assert split in ('train','val')
    path=home/'cache'/task/split/'pressure.npy'
    assert sha(path)==json.loads(path.with_suffix('.json').read_bytes())['sha256']
    y=torch.from_numpy(np.load(path,mmap_mode='c')).cuda()
    assert y.shape==(SIZES[split],256,256)
    return y

def lookup(folder,kind,keys,wait=5400):
    nchan=sum(CHANNELS[k] for k in keys)
    deadline=time.monotonic()+wait
    out=None
    for j in range(4):
        d=folder/kind/str(j)
        if not folder.is_absolute():
            from local517 import location
            local=location(folder.parent.parent)/folder.parent.name/folder.name/kind/str(j)
            if (local/'done.json').is_file() and (local/'done.json').read_bytes()==(d/'done.json').read_bytes():
                d=local
        p=d/'done.json'
        while not p.exists():
            if time.monotonic()>deadline:raise TimeoutError(str(p))
            time.sleep(3)
        rec=json.loads(p.read_bytes())
        n=SIZES[rec['split']]
        assert rec['kind']==kind and rec['shard']==j and rec['rows']==n//4
        assert sha(d/'record.npz')==rec['hashes']['record.npz']
        with np.load(d/'record.npz')as f:assert np.array_equal(f['ids'],np.arange(j,n,4))
        if out is None:out=torch.empty(n,nchan,256,256,dtype=torch.half,device='cuda')
        off=0
        for k in keys:
            p=d/(k+'.npy')
            assert sha(p)==rec['hashes'][p.name]
            a=np.load(p,mmap_mode='c')
            assert a.shape==(n//4,CHANNELS[k],256,256)and a.dtype==np.float16
            # Chunk transfers to keep peak host and device memory low.
            for i in range(0,len(a),256):
                z=torch.from_numpy(a[i:i+256]).cuda()
                out[4*i+j:4*(i+len(z))+j:4,off:off+CHANNELS[k]].copy_(z)
            off+=CHANNELS[k]
    return out

def save_model(p,net):
    tmp=p.with_suffix('.partial')
    torch.save({k:v.detach().cpu()for k,v in net.state_dict().items()},tmp)
    os.replace(tmp,p)
    return sha(p)

def learn(model,x,y,seed,steps=0,seconds=0,batch=16,lr=.00055,uncertainty=.018):
    assert bool(steps)^bool(seconds)
    g=torch.Generator(device=x.device).manual_seed(seed*107+187)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0005,
                          betas=(.9,.98),foreach=True)
    start=tick()
    dt=j=0
    model.train()
    while True:
        j+=1
        ids=torch.randint(len(y),(batch,),device=y.device,generator=g)
        opt.zero_grad(set_to_none=True)
        triple=model(x[ids].float())
        objective,err,rr=objectives(triple,y[ids],uncertainty)
        objective.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),.3)
        f=j/steps if steps else dt/seconds
        opt.param_groups[0]['lr']=lr*min(1.,.055+j/320.)*(.512+.488*math.cos(math.pi*f))
        opt.step()
        if j==1 or j%20==0 or j==steps or (seconds and dt>=seconds-4):
            dt=tick()-start
            if j==1 or j%1000==0:
                assert torch.isfinite(gn) and torch.isfinite(objective)
                print('step',j,round(dt,2),round(float(err),6),round(float(rr),5),float(gn),flush=True)
            if (steps and j>=steps) or (seconds and dt>=seconds):break
    assert torch.isfinite(gn) and torch.isfinite(objective)
    return dict(steps=j,train=dt,lr=lr,batch=batch,uncertainty=uncertainty)

@torch.no_grad()
def evaluate(model,x,y,cue,batch=24):
    model.eval()
    t=tick()
    out=[]
    for piece in x.split(batch):
        out.append(model(piece.float()))
    triple=tuple(torch.cat(v)for v in zip(*out))
    elapsed=tick()-t
    res={}
    for i in range(0,len(y),80):
        s=slice(i,i+80)
        m=summary(tuple(z[s]for z in triple),y[s],cue[s],True)
        for k,v in m.items():res.setdefault(k,[]).append(v)
    a={k:torch.cat(v).cpu().numpy() for k,v in res.items()}
    assert all(np.isfinite(v).all() for v in a.values())
    return a,elapsed

def execute(root,task,arm,slot,seed,bank='basis',steps=0,seconds=0,depth=2,width=48,
            lr=.00055,uncertainty=.018,batch=16):
    setting()
    here=root.parent
    path=here/bank/task
    label=f'{task}_{arm}_{seed}'
    cfg=root/(label+'.json')
    dest=cfg.with_suffix('.pt')
    data=cfg.with_suffix('.npz')
    if cfg.exists():
        record=json.loads(cfg.read_bytes())
        assert record['outputs']==sha(data)and record['weights']==sha(dest)
        assert record['seconds']==seconds and record['limit']==steps
        return
    keys=input_keys(arm)
    print('loading',label,keys,flush=True)
    torch.cuda.reset_peak_memory_stats()
    st=tick()
    x=lookup(path,'training',keys)
    y=targets(here,task,'train')
    torch.manual_seed(seed)
    model=Structure(arm,width,depth).cuda().to(memory_format=torch.channels_last)
    init=tick()-st
    n=sum(p.numel()for p in model.parameters())
    print('ready',label,n,round(init,2),tuple(x.shape),flush=True)
    rec=learn(model,x,y,seed,steps,seconds,batch,lr,uncertainty)
    rec.update(weights=save_model(dest,model),seed=seed,slot=slot,task=task,
               arm=arm,width=width,depth=depth,seconds=seconds,limit=steps,
               parameters=n,setup=init,peak=torch.cuda.max_memory_allocated(),bank=bank)
    print('trained',label,rec['steps'],rec['train'],flush=True)
    del x,y
    torch.cuda.empty_cache()
    val=targets(here,task,'val')
    table={}
    stats={}
    for kind in REGIMES:
        inp=lookup(path,kind,keys)
        cue=inp[:,2].float() if keys[0]=='untouched' else lookup(path,kind,['untouched'])[:,2].float()
        metrics,seconds0=evaluate(model,inp,val,cue)
        table.update({kind+'__'+k:v for k,v in metrics.items()})
        stats[kind]={k:float(v.mean()) for k,v in metrics.items()}
        stats[kind]['inference']=seconds0
        print('val',label,kind,*[round(stats[kind][k],6)for k in ('relative','gradient','risk50','energy50')],flush=True)
        del inp,cue
    with data.open('wb')as f:np.savez(f,**table)
    rec.update(outputs=sha(data),scores=stats,wall=tick()-st)
    put(cfg,rec)
    print('done',label,round(rec['wall'],2),[round(stats[k]['relative'],5) for k in REGIMES],flush=True)

if __name__=='__main__':
    root,slot=Path(sys.argv[1]),int(sys.argv[2])
    task='sv' if slot<4 else 'sm'
    arms=sys.argv[3].split(',')
    assert len(arms)==4
    execute(root,task,arms[slot%4],slot,int(sys.argv[4]),bank=sys.argv[5],
            steps=int(sys.argv[6]),seconds=int(sys.argv[7]))
