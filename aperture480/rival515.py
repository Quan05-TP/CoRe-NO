"""Matched raw-history controls for the OADAT SCD study."""
import json,sys,time,math
from pathlib import Path
import numpy as np
import torch
from banks513 import setting,REGIMES,sha,SIZES,put,NF
from profiles512 import sample,SALT
from profile_calibration import spectra,decision,apply
from reliability import transform
from spectral import real,tick
from calcheck import fit
from train514 import targets,learn,evaluate,lookup,save_model
from unroll515 import Learned,Inverse,Pair

def rebuild(y,kind,split,path,cal):
    idx=torch.arange(len(y),device=y.device)
    raw=sample(y,idx,kind,SALT[split])
    if cal=='untouched':return raw
    assert cal in ('profile','free')
    corrected=torch.empty_like(raw)
    for j in range(4):
        p=path/kind/str(j)
        meta=json.loads((p/'done.json').read_bytes())
        assert meta['salt']==SALT[split]and meta['split']==split
        assert sha(p/'record.npz')==meta['hashes']['record.npz']
        with np.load(p/'record.npz')as f:
            ids=torch.from_numpy(f['ids']).cuda()
            assert torch.equal(ids,idx[j::4])
            est=torch.from_numpy(f['est']).cuda()
            if cal=='profile':
                mix=torch.from_numpy(f['weights']).cuda()
                par=(est*mix[:,:,None,None]).sum(1)
            else:par=est[:,3]
            corrected[ids]=transform(raw[ids],*(-par).unbind(2))
    return corrected

def package(y,kind,split,path,op,cal,scale=None):
    z=rebuild(y,kind,split,path,cal)
    if op is None:
        v=real(z)
        if scale is None:scale=v.square().mean(0,keepdim=True).sqrt().clamp_min(.001)
        return (v/scale).clamp(-15.,15.),scale
    v=op.data(z)
    if scale is None:scale=v.square().mean().sqrt().clamp_min(.00001)
    h=lookup(path,kind,[cal])
    diff=(v[:12]@op.P).view(-1,256,256)-h[:12,0].float()
    residual=diff.norm()/h[:12,0].float().norm()
    print('history check',kind,float(residual),flush=True)
    assert residual<.002
    return Pair(h,v),scale

def execute(root,slot,arm,seed,bank='basis',steps=0,seconds=0,lr=.00055,
            width=32,k=3,uncertainty=.018,batch=16):
    setting()
    task='sv' if slot<4 else 'sm'
    mode,cal=arm.split('-')
    name=f'{task}_{arm}_{seed}'
    cfg=root/(name+'.json')
    dest=cfg.with_suffix('.pt')
    vals=cfg.with_suffix('.npz')
    if cfg.exists():
        d=json.loads(cfg.read_bytes())
        assert d['weights']==sha(dest) and d['outputs']==sha(vals)
        assert d['limit']==steps and d['seconds']==seconds
        return
    home=root.parent
    path=home/bank/task
    torch.cuda.reset_peak_memory_stats()
    st=tick()
    print('loading',name,flush=True)
    with torch.no_grad():
        op=None if mode=='learned' else fit(home,task,NF,.04,0)[0]
        t=tick()
        signal=spectra(home,NF,task,'train').contiguous()
        x,scale=package(signal,'training','train',path,op,cal)
        del signal
        y=targets(home,task,'train')
    torch.manual_seed(seed)
    net=Learned() if mode=='learned' else Inverse(op,mode,scale,width,k)
    net=net.cuda()
    for item in net.modules():
        if isinstance(item,torch.nn.Conv2d):item.to(memory_format=torch.channels_last)
    init=tick()-st
    print('ready',name,round(init,3),flush=True)
    rec=learn(net,x,y,seed,steps,seconds,batch,lr,uncertainty)
    rec.update(weights=save_model(dest,net),seed=seed,slot=slot,task=task,arm=arm,width=width,k=k,
               parameters=sum(u.numel()for u in net.parameters()),seconds=seconds,limit=steps,
               peak=torch.cuda.max_memory_allocated(),setup=init,operator=t-st,bank=bank)
    print('trained',name,rec['steps'],round(rec['train'],2),flush=True)
    del x,y
    torch.cuda.empty_cache()
    val=targets(home,task,'val')
    signal=spectra(home,NF,task,'val').contiguous()
    table={}
    stats={}
    for kind in REGIMES:
        x,_=package(signal,kind,'val',path,op,cal,scale)
        cue=lookup(path,kind,['untouched'])[:,2].float()
        metrics,duration=evaluate(net,x,val,cue)
        stats[kind]={k:float(v.mean()) for k,v in metrics.items()}
        stats[kind]['inference']=duration
        table.update({kind+'__'+k:v for k,v in metrics.items()})
        print('val',name,kind,*[round(stats[kind][k],6)for k in ('relative','gradient','risk50','energy50')],flush=True)
        del x,cue
    with vals.open('wb')as f:np.savez(f,scale=scale.cpu().numpy(),**table)
    rec.update(outputs=sha(vals),scores=stats,wall=tick()-st)
    put(cfg,rec)
    print('done',name,round(rec['wall'],2),[round(stats[k]['relative'],5)for k in REGIMES],flush=True)

if __name__=='__main__':
    folder,slot=Path(sys.argv[1]),int(sys.argv[2])
    arms=sys.argv[3].split(',')
    assert len(arms)==4
    execute(folder,slot,arms[slot%4],int(sys.argv[4]),sys.argv[5],int(sys.argv[6]),int(sys.argv[7]))
