"""Comparative training from identical signal transformations on each device."""
from pathlib import Path
import sys,json,math,time
import torch
import numpy as np
from stage import sha,put
from banks513 import setting,REGIMES,CHANNELS,NF,SIZES
from train514 import save_model,lookup,evaluate,targets
from project521 import FIELDS
from spectral import tick
from calcheck import fit
from unroll515 import Pair,Inverse,Learned
from structure514 import objectives
from local517 import location
from contrasts522 import Fusion,MODES
from feedback528 import Feedback,KINDS
from decisions535 import POLICIES,Decision
CHANNELS.update(FIELDS)

def metadata(d,kind,key,n):
    assert key in ('aux','measured')
    dest=None
    for j in range(4):
        folder=d/kind/str(j)
        p=folder/'record.npz'
        rec=json.loads((folder/'done.json').read_bytes())
        assert rec['kind']==kind and rec['shard']==j and rec['rows']==n//4
        assert rec['hashes']['record.npz']==sha(p)
        with np.load(p,allow_pickle=False)as z:
            assert np.array_equal(z['ids'],np.arange(j,n,4))
            v=torch.from_numpy(z[key])
            assert v.ndim==2 and torch.isfinite(v).all()
            if dest is None:dest=torch.empty(n,v.size(1),device='cuda')
            dest[j::4]=v.cuda()
    return dest

def select(root,task,folder):
    path=root/folder/task
    local=location(root)/folder/task
    # Keep fallback to shared storage on a replacement node.
    if all((local/k/str(j)/'done.json').exists() and
           (local/k/str(j)/'done.json').read_bytes()==(path/k/str(j)/'done.json').read_bytes()
           for j in range(4)for k in REGIMES):return local
    return path

def pack(path,kind,mode,scale=None):
    if mode in MODES or mode in KINDS or mode in POLICIES:
        h=lookup(path,kind,list(FIELDS))
        v=metadata(path,kind,'aux',len(h))
        if mode in KINDS:
            m=metadata(path,kind,'measured',len(h))
            if scale is None:scale=m.square().mean().sqrt().clamp_min(.00001)
            return Pair(h,torch.cat((v,m),1)),h[:,2].float(),scale
        return Pair(h,v),h[:,2].float(),None
    keys=['uncal','auto']
    h=lookup(path,kind,keys)
    v=metadata(path,kind,'measured',len(h))
    if mode=='learned':
        if scale is None:scale=v.square().mean(0,keepdim=True).sqrt().clamp_min(.00001)
        return (v/scale).clamp(-15.,15.),h[:,2].float(),scale
    if scale is None:scale=v.square().mean().sqrt().clamp_min(.00001)
    return Pair(h[:,4:],v),h[:,2].float(),scale

def network(home,task,arm,width,depth,scale):
    if arm in MODES:model=Fusion(arm,width,depth)
    elif arm in POLICIES:model=Decision(arm,width,depth)
    elif arm in ('learned','rawnet'):model=Learned()
    else:
        with torch.no_grad():op=fit(home,task,NF,.04,0)[0]
        model=(Feedback if arm in KINDS else Inverse)(op,arm,scale,width,depth)
    model=model.cuda()
    for mod in model.modules():
        if isinstance(mod,torch.nn.Conv2d):mod.to(memory_format=torch.channels_last)
    return model

def learn(model,x,y,seed,steps,seconds,batch,lr,uncertainty,coefficient):
    assert bool(steps)^bool(seconds)
    g=torch.Generator(device=x.device).manual_seed(seed*107+187)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0005,betas=(.9,.98),foreach=True)
    start=tick()
    dt=j=0
    model.train()
    while True:
        j+=1
        ids=torch.randint(len(y),(batch,),device=y.device,generator=g)
        opt.zero_grad(set_to_none=True)
        q,r=x[ids].float(),y[ids]
        if isinstance(model,(Fusion,Feedback)):obj,err,rr=model.loss(q,r,uncertainty,coefficient)
        else:obj,err,rr=objectives(model(q),r,uncertainty)
        obj.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),.3)
        f=j/steps if steps else dt/seconds
        opt.param_groups[0]['lr']=lr*min(1.,.055+j/320.)*(.512+.488*math.cos(math.pi*f))
        opt.step()
        if j==1 or j%20==0 or j==steps or (seconds and dt>=seconds-4):
            dt=tick()-start
            if j==1 or j%1000==0:
                assert torch.isfinite(gn)and torch.isfinite(obj)
                print('step',j,round(dt,3),round(float(err),6),round(float(rr),5),float(gn),flush=True)
            if (steps and j>=steps) or (seconds and dt>=seconds):break
    assert torch.isfinite(gn) and torch.isfinite(obj)
    return dict(steps=j,train=dt,lr=lr,batch=batch,uncertainty=uncertainty,coefficient=coefficient)

def run(root,slot,arm,seed,steps,seconds,width=48,depth=2,lr=.00055,coefficient=.12,
        batch=16,uncertainty=.018,folder='candidate521',loader=pack,factory=network,charge_setup=False):
    request=seconds
    if charge_setup:assert seconds>0 and not steps
    setting()
    task='sv' if slot<4 else 'sm'
    here=root.parent
    label=f'{task}_{arm}_{seed}'
    cfg=root/(label+'.json')
    weights=cfg.with_suffix('.pt')
    data=cfg.with_suffix('.npz')
    if cfg.exists():
        rec=json.loads(cfg.read_bytes())
        assert rec['weights']==sha(weights)and rec['outputs']==sha(data)
        assert rec.get('charge_setup',False)==charge_setup
        assert (rec['seconds'],rec['limit'],rec['width'],rec['depth'],rec['batch'],rec['lr'],
                rec['uncertainty'],rec['coefficient'],rec['bank'])==(
                 seconds,steps,width,depth,batch,lr,uncertainty,coefficient,folder)
        return
    deadline=time.monotonic()+7200
    while not all((here/folder/f'slot{i}.json').exists()for i in range(slot//4*4,slot//4*4+4)):
        if time.monotonic()>=deadline:raise TimeoutError(folder)
        time.sleep(3)
    path=select(here,task,folder)
    print('loading',label,flush=True)
    torch.cuda.reset_peak_memory_stats()
    st=tick()
    x,cue,scale=loader(path,'expanded',arm)
    del cue
    y=targets(here,task,'train')
    assert len(x)==len(y)==14000
    torch.manual_seed(seed)
    net=factory(here,task,arm,width,depth,scale)
    if isinstance(net,Inverse):
        residual=((x.v[:12]@net.op.P).reshape(-1,256,256)-x.x[:12,0].float()).norm()/x.x[:12,0].float().norm()
        assert residual<.002,residual
    if isinstance(net,Feedback):
        residual=((x.v[:12,13:]@net.op.P).reshape(-1,256,256)-x.x[:12,12].float()).norm()/x.x[:12,12].float().norm()
        assert residual<.002,residual
    params=sum(p.numel()for p in net.parameters())
    init=tick()-st
    print('ready',label,params,round(init,2),flush=True)
    if charge_setup:
        seconds=request-init
        assert seconds>5,(request,init)
    meta=learn(net,x,y,seed,steps,seconds,batch,lr,uncertainty,coefficient)
    meta.update(weights=save_model(weights,net),task=task,slot=slot,arm=arm,seed=seed,
                seconds=request,limit=steps,width=width,depth=depth,setup=init,bank=folder,
                charge_setup=charge_setup,fit_limit=seconds,
                peak=torch.cuda.max_memory_allocated(),parameters=params)
    print('trained',label,meta['steps'],meta['train'],flush=True)
    del x,y
    torch.cuda.empty_cache()
    y=targets(here,task,'val')
    matrix={}
    stats={}
    if scale is not None:matrix['scale']=scale.cpu().numpy()
    for kind in REGIMES:
        q,cue,_=loader(path,kind,arm,scale)
        metrics,dt=evaluate(net,q,y,cue)
        row={k:float(v.astype(float).mean())for k,v in metrics.items()}
        row['inference']=dt
        stats[kind]=row
        matrix.update({kind+'__'+k:v for k,v in metrics.items()})
        print('val',label,kind,*[round(row[k],6)for k in ('relative','gradient','risk50','energy50')],flush=True)
        del q,cue
    with data.open('wb')as f:np.savez(f,**matrix)
    meta.update(scores=stats,outputs=sha(data),wall=tick()-st)
    put(cfg,meta)
    print('done',label,round(meta['wall'],3),[round(stats[k]['relative'],5)for k in REGIMES],flush=True)

if __name__=='__main__':
    root,slot=Path(sys.argv[1]),int(sys.argv[2])
    arms=sys.argv[3].split(',')
    assert len(arms)==4
    run(root,slot,arms[slot%4],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),
        int(sys.argv[7]),int(sys.argv[8]),float(sys.argv[9]),float(sys.argv[10]))
