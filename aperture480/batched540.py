"""Use each immutable held-out feature shard across models assigned to a GPU.

Each checkpoint makes its own predictions from the same recorded inputs.
Memory reuse occurs only for fixed geometry and preprocessing. No labels,
ensembling, test adaptation, batch statistics or inter-model features.
"""
from pathlib import Path
import json,sys,time
import numpy as np
import torch
from stage import put,sha
from spectral import tick
from calcheck import fit
from banks513 import NF,setting,REGIMES
from challenge527 import CONDITIONS
from fit522 import MODES,KINDS,POLICIES,FIELDS,Pair,Feedback,Inverse,metadata,lookup,select,network
from metrics526 import predicted_risk
from blind529 import fold_index,restore,load_verified,array,is_complete,launch
from ledger529 import pieces
from transfer542 import STEER,Steering,directions
from lag545 import LAGS,Lag
from use552 import COMMON,VIEWS,added,stamps as calibration_stamps,raw_observation

def shared_net(home,task,rec,cfg,op):
    arg=rec['arm']
    with np.load(cfg.with_suffix('.npz'),allow_pickle=False)as f:
        scale=torch.from_numpy(f['scale']).cuda() if 'scale' in f.files else None
    width,depth=rec['width'],rec['depth']
    if arg in MODES or arg in POLICIES:
        assert scale is None
        model=network(home,task,arg,width,depth,None)
    elif arg in ('learned','rawnet'):
        assert scale.shape==(1,NF*64) and torch.isfinite(scale).all() and scale.min()>0
        model=network(home,task,arg,width,depth,None)
        model.register_buffer('normfactor',scale,persistent=False)
    else:
        assert op is not None and scale is not None and scale.numel()==1 and scale.item()>0.
        if arg in LAGS:model=Lag(op,arg,scale,width,depth).cuda()
        elif arg in STEER:model=Steering(op,arg,scale,directions(home,task),width,depth).cuda()
        else:model=(Feedback if arg in KINDS else Inverse)(op,arg,scale,width,depth).cuda()
        for mod in model.modules():
            if isinstance(mod,torch.nn.Conv2d):mod.to(memory_format=torch.channels_last)
    return restore(model,cfg.with_suffix('.pt'))

def inputs(cache,kind,split,n):
    stamps=[]
    for j in range(4):
        path=cache/kind/str(j)/'done.json'
        meta=json.loads(path.read_bytes())
        assert meta['split']==split and meta['kind']==kind and meta['shard']==j
        if split=='test':assert 'wave' not in meta
        stamps.append(sha(path))
    h=lookup(cache,kind,list(FIELDS))
    v=metadata(cache,kind,'aux',n)
    m=metadata(cache,kind,'measured',n)
    assert h.shape==(n,20,256,256)and v.shape==(n,13)and m.shape==(n,64*NF)
    return h,v,m,stamps

def bind(h,v,m,arm,model=None):
    if arm in KINDS+STEER+LAGS:return Pair(h,torch.cat((v,m),1))
    if arm in MODES or arm in POLICIES:return Pair(h,v)
    if arm in ('learned','rawnet'):return (m/model.normfactor).clamp(-15.,15.)
    assert arm in ('lpd','plpd','modl','primal','corrected')
    return Pair(h[:,12:16],m)

@torch.no_grad()
def predict(model,x):
    start=tick()
    p=[]
    r=[]
    for sample in x.split(24):
        z,_,edge=model(sample.float())
        p.append(z)
        r.append(predicted_risk(edge))
    a,b=torch.cat(p).float(),torch.cat(r).float()
    dt=tick()-start
    assert a.shape==(len(x),256,256) and b.shape==(len(x),1024)
    return a,b,dt

@torch.no_grad()
def run_pressure(folder,specs,task,split):
    home=folder.parent
    start=tick()
    queue=[]
    for spec in specs:
        assert spec['track']=='pressure' and spec['token'].startswith(task+'_')
        assert spec['folder'].isidentifier()
        rec,cfg=load_verified(home/spec['folder'],spec['token'])
        assert rec['bank'] in (COMMON,*VIEWS) and rec['weights']==spec['weights'] and rec['task']==task
        dst=folder/spec['track']/spec['folder']/spec['token']
        dst.mkdir(parents=True,exist_ok=True)
        if not is_complete(dst,spec,split):queue.append((spec,rec,cfg,dst))
    if not queue:return
    info=fold_index(home,task,split,'signal')
    kinds=CONDITIONS if split=='test' else REGIMES
    cache=select(home,task,'blind527' if split=='test' else 'candidate521')
    required=any(r['arm'] not in MODES+POLICIES+('learned','rawnet') for _,r,_,_ in queue)
    op=fit(home,task,NF,.04,0)[0] if required else None
    models=[shared_net(home,task,r,cfg,op)for _,r,cfg,_ in queue]
    stamps={view:{} for view in (COMMON,*VIEWS)if any(r['bank']==view for _,r,_,_ in queue)}
    times=[{} for _ in queue]
    hashes=[{} for _ in queue]
    loading={}
    init=tick()-start
    for kind in kinds:
        t=tick()
        h,v,m,reference=inputs(cache,kind,split,info['n'])
        raw=raw_observation(home,task,split,kind)if any(r['arm']=='rawnet'for _,r,_,_ in queue)else None
        loading[kind]=tick()-t
        # Rotate the order deterministically to spread cold starts.
        for view in stamps:
            stamps[view][kind]=calibration_stamps(home,task,view,kind,split)
            assert stamps[view][kind][:4]==reference
            if view!=COMMON:
                t=tick()
                a,m=added(home,task,kind,split,view,info['n'])
                h[:,12:16].copy_(a)
                del a
                loading[view+'_'+kind]=tick()-t
            for s in range(len(queue)):
                j=(s+kinds.index(kind))%len(queue)
                spec,rec,cfg,dst=queue[j]
                if rec['bank']!=view:continue
                x=bind(h,v,raw if rec['arm']=='rawnet'else m,rec['arm'],models[j])
                pred,risk,times[j][kind]=predict(models[j],x)
                for arr,name in ((pred,kind+'_pred'),(risk,kind+'_risk')):
                    hashes[j][name+'.npy']=array(dst/name,arr)
                print('inference',spec['folder'],cfg.stem,kind,round(times[j][kind],3),flush=True)
                del x,pred,risk,arr
        del h,v,m,raw
    elapsed=tick()-start
    for i,(spec,rec,cfg,dst)in enumerate(queue):
        assert len(hashes[i])==2*len(kinds)
        put(dst/'done.json',dict(inputs=info,spec=spec,split=split,training_record=sha(cfg),
            predictions=hashes[i],transforms=stamps[rec['bank']],inference=times[i],
            shared_time=dict(setup=init,read=loading,models=len(queue),wall=elapsed)))
        print('sealed',spec['folder'],cfg.stem,len(kinds),flush=True)

def run(folder,slot,manifest,split):
    assert __debug__ and split in ('val','test') and slot in range(8)
    setting()
    start=tick()
    plan=json.loads(manifest.read_bytes())
    assert plan['release']=='OADAT' and plan['split']==split
    assert list(pieces(plan))
    jobs=plan['jobs'][str(slot)]
    for task in ('sv','sm'):
        entries=[s for s in jobs if s['track']=='pressure' and s['token'].startswith(task+'_')]
        if entries:
            run_pressure(folder,entries,task,split)
            torch.cuda.empty_cache()
    for spec in jobs:
        if spec['track']=='bp':launch(folder,spec,split)
        else:assert spec['token'].split('_')[0] in ('sv','sm')
    print('complete',slot,len(jobs),round(tick()-start,1),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
