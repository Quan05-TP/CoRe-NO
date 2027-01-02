"""Train-only pressure recovery under multiple receiver transfer hypotheses.

Each sensor array has one controller fit on other source shards and one final
controller fit for unseen records. Learn which phase/gain model to invert and
when to use an alternate impulse-response correction instead. No target-derived
observations, names of perturbations or index enter the policy.
"""
from pathlib import Path
import sys,json,os,time
import torch
import numpy as np
from banks513 import NF,setting,SIZES,REGIMES,Profile,training_source
from profiles512 import sample,SALT,disparity
from challenge527 import perturb,CONDITIONS
from profile_calibration import spectra
from calcheck import fit
from route518 import shape_features,weight,pack,clean_error
from controller518 import records,train_gate,Recalibrate
from guard517 import Shape,avg
from distortion520 import train,build,Causal
from ambiguity513 import history
from spectral import tick,real
from stage import put,sha
from local517 import resolve,location,transfer

ACTIONS=('uncal','timing','filter','auto')
FIELDS={'uncal':4,'timing':4,'filter':4,'auto':4,'witness':4}
def expand(src):
    idx=torch.arange(len(src),device=src.device)
    common=sample(src,idx,'training',SALT['train'])
    rng=torch.Generator(device=src.device).manual_seed(7123413)
    u=torch.rand(len(src),device=src.device,generator=rng)
    # Independent transfers on 35% of training rows. For a fifth of that
    # allocation retain the original phase/gain perturbation as well.
    h=torch.cat([r for _,r,_ in build(src,731986)]).contiguous()
    return torch.where((u<.35)[:,None,None],torch.where((u<.07)[:,None,None],common,src)*h,common)

def train_route(src,path,j):
    private=j<4
    own=torch.arange(len(src),device=src.device)%4==j
    donor=src[~own] if private else src
    model=Shape(donor[:10000])
    raw=sample(src,torch.arange(len(src),device=src.device),'training',SALT['train'])
    arr=records(path/'training',len(src),src.device)
    z=pack(arr,raw,model)
    regret=clean_error(raw,src,arr)
    # For each training record, the route fit never gets that record's
    # candidate benefits. Existing training covariance fits share donors.
    first=train_gate(z[~own],regret[~own],seed=25197,iterations=1100)
    second=train(donor,seed=417121,epochs=4,steps=850)
    return model,first,second

def policy(src,path,j,folder,timeout=2400):
    import fcntl
    folder.mkdir(exist_ok=True,parents=True)
    archive=folder/f'fold{j}.pt'
    meta=archive.with_suffix('.json')
    with archive.with_suffix('.lock').open('a')as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if meta.is_file():
            r=json.loads(meta.read_bytes())
            assert r['fold']==j and r['sha256']==sha(archive)
            params=torch.load(archive,map_location='cpu',weights_only=True)
            first=Recalibrate(params['first']['mu'].size(1))
            first.load_state_dict(params['first'])
            second=Causal(src.size(2))
            second.load_state_dict(params['second'])
            donor=src[torch.arange(len(src),device=src.device)%4!=j]
            return Shape(donor[:10000]),first.to(src.device).eval(),second.to(src.device).eval()
        t=tick()
        result=train_route(src,path,j)
        write=archive.with_suffix('.partial')
        torch.save({n:{k:v.detach().cpu()for k,v in m.state_dict().items()}
                    for n,m in zip(('first','second'),result[1:])},write)
        os.replace(write,archive)
        put(meta,dict(fold=j,seconds=tick()-t,sha256=sha(archive)))
        return result

def submit_candidates(profile,y):
    z,est,cost,w=profile.infer(y[:,:,:64])
    # Geometry variations are computed on a single canonical reference.
    from ambiguity513 import directions
    var=[]
    for i,mode in enumerate(('piece','slow','free'),1):
        _,v=directions(profile.mods[-1],y,*est[:,i].unbind(2),mode,n=12)
        var.append(v*w[:,i,None,None])
    return dict(est=est,cost=cost,weights=w,var=sum(var))

def proposals(y,arr,system):
    ref,route,transfer_net=system
    x=pack(arr,y,ref)
    w=weight(route,x,.22)
    timing=avg(y,arr['est'],w)
    filt,detected,gain=transfer_net.correction(y,mode='all')
    # Require a confident filter decision and a substantial predicted change.
    a=arr['est']
    power=(a[:,3,:,0].square().mean(1)+100.*a[:,3,:,1].square().mean(1)).sqrt()
    filt_strength=((filt-y).abs().square().mean((1,2))/y.abs().square().mean((1,2)).clamp_min(1.e-10)).sqrt()
    p=((detected-.55)/.42).clamp(0.,1.)*((filt_strength-.038)/.10).clamp(0.,1.)
    mixed=timing+(filt-timing)*p[:,None,None]
    # Keep each mutually incompatible response available for the image model.
    vectors=torch.cat((w,arr['weights'],torch.stack((detected,gain,p,filt_strength,power),1)),1)
    return dict(uncal=y,timing=timing,filter=filt,auto=mixed),vectors

def get_profile(src,j):
    return Profile(training_source(src,j),n=6500) if j<4 else Profile(src[:,:,:64])

@torch.no_grad()
def write_shard(dst,src,split,j,kind,system,profile,op):
    dst.mkdir(exist_ok=True,parents=True)
    end=dst/'done.json'
    if end.exists():
        rec=json.loads(end.read_bytes())
        assert rec['kind']==kind and rec['shard']==j and rec['split']==split
        assert all(sha(dst/k)==v for k,v in rec['hashes'].items())
        return rec
    ids=torch.arange(j,len(src),4,device=src.device)
    assert len(ids)==SIZES[split]//4
    assert (split=='train')==(kind=='expanded')
    if split=='test':
        data=perturb(src[ids],ids,kind,SALT[split])
    else:data=expand(src)[ids] if kind=='expanded' else sample(src[ids],ids,kind,SALT[split])
    arrays={}
    for k,c in FIELDS.items():
        arrays[k]=np.lib.format.open_memmap(dst/(k+'.partial'),mode='w+',dtype='float16',
                                shape=(len(ids),c,256,256))
    meta=[]
    vectors=[]
    metrics=[]
    tv=tick()
    compute=0.
    for i in range(0,len(ids),96):
        y=data[i:i+96]
        t=tick()
        arr=submit_candidates(profile,y)
        out,extra=proposals(y,arr,system)
        maps={k:history(op,z)for k,z in out.items()}
        mus=[]
        from reliability import transform
        for est in arr['est'].unbind(1):
            v=transform(y,*(-est).unbind(2))
            mus.append((op.data(v)@op.P).view(len(y),256,256))
        maps['witness']=torch.stack(mus,1)
        compute+=tick()-t
        for k,m in maps.items():
            assert m.abs().max()<65500
            arrays[k][i:i+len(y)]=m.half().cpu().numpy()
        if split!='test':
            clean=src[ids[i:i+len(y)]]
            metrics.append(torch.stack([disparity(v,clean)for v in out.values()],1).cpu().numpy())
        vectors.append(extra.cpu().numpy())
        # The auto waveform is the common input for strong iterative controls.
        meta.append(op.data(out['auto']).cpu().numpy())
        if i%960==0:print('image',kind,j,i,round(compute,2),round(tick()-tv,2),flush=True)
    for a in arrays.values():a.flush()
    del a,arrays
    hashes={}
    for k in FIELDS:
        q=dst/(k+'.npy')
        os.replace(dst/(k+'.partial'),q)
        hashes[q.name]=sha(q)
    with (dst/'record.npz').open('wb') as f:
        np.savez(f,ids=ids.cpu().numpy(),aux=np.concatenate(vectors),measured=np.concatenate(meta))
    hashes['record.npz']=sha(dst/'record.npz')
    entry=dict(split=split,kind=kind,shard=j,rows=len(ids),compute=compute,hashes=hashes,
               elapsed=tick()-tv)
    if metrics:
        entry['wave']=np.concatenate(metrics).mean(0,dtype=np.float64).tolist()
    put(end,entry)
    print('record',kind,j,round(entry['elapsed'],2),entry.get('wave',[]),flush=True)
    return entry

def execute(root,slot,test=False):
    setting()
    task='sv' if slot<4 else 'sm'
    j=slot%4
    home=root.parent
    t0=tick()
    path=resolve(home,task,'basis')
    local=location(home)/root.name/task
    src=spectra(home,NF,task,'train').contiguous()
    op=fit(home,task,NF,.04,0)[0]
    print('operator',slot,tick()-t0,flush=True)
    rows=[]
    for stage in (('test',) if test else ('train','val')):
        t=tick()
        x=src if stage=='train' else spectra(home,NF,task,stage).contiguous()
        inst=j if stage=='train' else 4
        prof=get_profile(src,inst)
        fitpath=home/'candidate521'/task/'controllers'
        if test:assert (fitpath/'fold4.json').exists()
        system=policy(src,path,inst,fitpath)
        setup=tick()-t
        print('trained',slot,stage,setup,flush=True)
        todo=('expanded',)if stage=='train'else REGIMES
        if stage=='test':
            todo=CONDITIONS
        for k in todo:
            d=local/k/str(j)
            rec=write_shard(d,x,stage,j,k,system,prof,op)
            assert transfer((d,root/task/k/str(j)))
            rows.append(dict(entry=rec,setup=setup))
        del x,prof,system
        torch.cuda.empty_cache()
    put(root/f'slot{slot}.json',dict(task=task,slot=slot,rows=rows,seconds=tick()-t0,
                                   peak=torch.cuda.max_memory_allocated()))
    print('done',task,slot,tick()-t0,flush=True)

if __name__=='__main__':
    assert sys.argv[3]in ('development','blind')
    execute(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=='blind')
