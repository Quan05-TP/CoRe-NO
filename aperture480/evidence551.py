"""Estimate supported correction mechanisms from training observations only.

Retain the original histories as common controls. Override the automatic
proposal and its trajectory only. A separate covariance scores competing
corrections of the same observation. Validation and withheld test references
are never opened by this module.
"""
from pathlib import Path
import os,json,sys,time,math
import numpy as np
import torch
from stage import sha,put
from project521 import expand
from profiles512 import SALT,sample,disparity
from profile_calibration import spectra
from orbit550 import Orbit,describe
from profile546 import refine
from closure import subspace
from challenge527 import CONDITIONS,perturb
from local517 import location,transfer
from banks513 import REGIMES,setting,SIZES,NF
from calcheck import fit
from ambiguity513 import history
from reliability import transform
from distortion520 import Causal
from spectral import tick

BANK='responses551'
HELD='withheld551'
LEVELS=('coarse','orbit','detached')
VIEWS={'low551':'coarse','precise551':'orbit','fixed551':'detached'}
PRIMARY='precise551'
UNION='pooled553'
UHELD='withheld553'
UVIEW='union553'
def source_for(view,blind):
    if view==UVIEW:return UHELD if blind else UNION
    assert view in VIEWS
    return HELD if blind else BANK

def filtered(y,net):
    z,detected,gain=net.correction(y,mode='all')
    ratio=((z-y).abs().square().mean((1,2))/y.abs().square().mean((1,2)).clamp_min(1.e-12)).sqrt()
    gate=((detected-.55)/.42).clamp(0.,1.)*((ratio-.038)/.10).clamp(0.,1.)
    return z,gate

def select_model(est,cost,df):
    # Compare per-dimension penalties on the source-only relative energy.
    # Use common log ratios to remove record amplitude.
    a=(cost/cost.amin(1,keepdim=True)).log()*4096.
    penalty=cost.new_tensor(df)*28.
    penalty[0]=-110.
    return (a+penalty).argmin(1)

def polish(profile,y,space,t,g):
    # The spread of the warm estimate determines shrinkage of the
    # displacement in coefficient space. The zero branch stays unchanged.
    T,G=space
    a,b=refine(profile.high,y,space,t,g,4,1.e-5,(.025,.35))
    amount=(1.-len(T)/t.square().sum(1,keepdim=True).clamp_min(.1)).clamp(0.,1.)
    precision=(len(G)/(g/.08).square().sum(1,keepdim=True).clamp_min(.1)).clamp(.08,1.)
    return torch.lerp(t,a,amount),torch.lerp(g,b,1.-.55*precision)

def refine_decision(profile,y,est,winner,groups):
    ans=est[torch.arange(len(y),device=y.device),winner].clone()
    # The high-dimensional solution is retained at low bandwidth, as a
    # calibration stress study showed poor conditioning on independent drift.
    for i,u in enumerate(groups[:-1],1):
        ids=torch.nonzero(winner==i,as_tuple=False).flatten()
        if not len(ids):continue
        t,g=ans[ids].unbind(2)
        a,b=polish(profile,y[ids],u,t,g)
        ans[ids]=torch.stack([a,b],2)
    return ans

def restore(y,param,filt,p):
    # Pass through the original response if no timing correction is supported.
    z=transform(y,*(-param).unbind(2))
    return z+(filt-z)*p[:,None,None]

def proposals(model,y,net,controls=True):
    est,cost=model.rank(y)
    winner=select_model(est,cost,model.df)
    coarse=est[torch.arange(len(y),device=y.device),winner]
    fine=refine_decision(model,y,est,winner,model.groups)
    filt,p=filtered(y,net)
    ans={'orbit':restore(y,fine,filt,p)}
    if controls:
        ans['coarse']=restore(y,coarse,filt,p)
        old=(model.groups,model.df)
        try:
            model.groups=[subspace(m,y.device)for m in ('piece','slow','free')]
            model.df=[0]+[len(a)+len(b)for a,b in model.groups]
            second,alt=model.rank(y)
            peak=select_model(second,alt,model.df)
            other=refine_decision(model,y,second,peak,model.groups)
            ans['detached']=restore(y,other,filt,p)
        finally:
            model.groups,model.df=old
    stats=torch.stack([winner.float(),p,(coarse[:,:,0]-fine[:,:,0]).square().mean(1).sqrt()],1)
    return ans,stats

def frozen(home,task,fold):
    name=home/'candidate521'/task/'controllers'/f'fold{fold}.pt'
    meta=json.loads(name.with_suffix('.json').read_bytes())
    assert meta['fold']==fold and sha(name)==meta['sha256']
    params=torch.load(name,map_location='cpu',weights_only=True)
    net=Causal(NF)
    net.load_state_dict(params['second'],strict=True)
    return net.cuda().eval(),meta['sha256']

def fingerprint(model):
    import hashlib
    return [hashlib.sha256((a.T@a).cpu().numpy().tobytes()+
              (b.T@b).cpu().numpy().tobytes()).hexdigest()for a,b in model.groups]

def inputs(src,aug,j,stage,kind):
    ids=torch.arange(j,len(src),4,device=src.device)
    if stage=='train':
        assert kind=='expanded' and len(aug)==len(src)
        inp=aug[ids]
    elif stage=='val':
        assert kind in REGIMES
        inp=sample(src[ids],ids,kind,SALT[stage])
    else:
        assert stage=='test' and kind in CONDITIONS
        inp=perturb(src[ids],ids,kind,SALT[stage])
    return ids,inp

def shard(dst,task,stage,kind,context,model,net,op,src,aug,j,levels):
    dst.mkdir(parents=True,exist_ok=True)
    meta=dst/'done.json'
    if meta.is_file():
        state=json.loads(meta.read_bytes())
        assert (state['kind'],state['split'],state['shard'],state['task'],state['levels'])==(
                   kind,stage,j,task,list(levels))
        assert all(sha(dst/p)==h for p,h in state['hashes'].items())
        return state
    ids,y=inputs(src,aug,j,stage,kind)
    assert len(ids)==SIZES[stage]//4
    arrays={k:np.lib.format.open_memmap(dst/(k+'.partial'),mode='w+',dtype=np.float16,
              shape=(len(ids),4,256,256))for k in levels}
    measured={k:[]for k in levels}
    values=[]
    aux=[]
    t0=tick()
    prior=back=0.
    for pos in range(0,len(ids),96):
        sl=slice(pos,pos+96)
        t=tick()
        cand,a=proposals(model,y[sl],net,controls=any(k!='orbit'for k in levels))
        prior+=tick()-t
        for k in levels:
            t=tick()
            obs=cand[k]
            h=history(op,obs)
            v=op.data(obs)
            assert torch.isfinite(v).all()and h.abs().max()<65500
            back+=tick()-t
            arrays[k][sl]=h.half().cpu().numpy()
            measured[k].append(v.cpu().numpy())
        aux.append(a.cpu().numpy())
        if stage!='test':
            ref=src[ids[sl]]
            values.append(torch.stack([disparity(cand[k],ref)for k in levels],1).cpu().numpy())
        if pos%960==0:
            print('response',task,j,kind,pos,round(prior,3),round(back,3),flush=True)
    for v in arrays.values():v.flush()
    del v,arrays
    hashes={}
    for k in levels:
        path=dst/(k+'.npy')
        os.replace(dst/(k+'.partial'),path)
        hashes[path.name]=sha(path)
    params={k:np.concatenate(v)for k,v in measured.items()}
    stats=np.concatenate(aux)
    with (dst/'record.npz').open('wb')as out:np.savez(out,ids=ids.cpu().numpy(),stats=stats,**params)
    hashes['record.npz']=sha(dst/'record.npz')
    state=dict(kind=kind,split=stage,shard=j,task=task,context=context,levels=list(levels),rows=len(ids),
         hashes=hashes,prior=prior,imaging=back,elapsed=tick()-t0)
    if stage!='test':
        state['wave']=np.concatenate(values).mean(0,dtype=np.float64).tolist()
        state['routes']=np.bincount(stats[:,0].astype(int),minlength=len(model.df)).tolist()
        state['gate']=stats[:,1:].mean(0,dtype=np.float64).tolist()
    put(meta,state)
    print('ready',task,kind,j,round(state['elapsed'],2),state.get('wave',[]),flush=True)
    return state

@torch.no_grad()
def execute(root,slot,blind=False,levels=LEVELS,unified=False):
    setting()
    assert root.name==source_for(UVIEW if unified else PRIMARY,blind)
    assert set(levels)<=set(LEVELS)and 'orbit'in levels
    home=root.parent
    task='sv' if slot<4 else 'sm'
    j=slot%4
    folder=location(home)/root.name/task
    start=tick()
    train=spectra(home,NF,task,'train').contiguous()
    aug=expand(train)
    assert len(train)==14000
    op=fit(home,task,NF,.04,0)[0]
    base=tick()-start
    print('operator',task,slot,round(base,2),flush=True)
    rows=[]
    for split in (('test',) if blind else ('train','val')):
        t0=tick()
        x=train if split=='train'else spectra(home,NF,task,split).contiguous()
        assert len(x)==SIZES[split]
        fold=j if split=='train'else 4
        ids=torch.arange(len(train),device=train.device)%4!=fold
        if unified:
            from pooled553 import Pooled
            model=Pooled(train[ids],aug[ids],160)
        else:model=Orbit(train[ids],aug[ids],160)
        net,h=frozen(home,task,fold)
        context=dict(fold=fold,donors=int(ids.sum()),df=model.df,geometry=fingerprint(model),filter=h)
        print('learned',task,context['df'],context['donors'],flush=True)
        if blind:
            # Require the same fitted projector ranks and controller as the
            # validation run. Floating eigenvectors need not be bit identical.
            state=json.loads((home/(UNION if unified else BANK)/task/'clean'/str(j)/'done.json').read_bytes())
            assert all(state['context'][k]==context[k]for k in ('df','fold','filter','donors'))
        setup=tick()-t0
        kinds=('expanded',) if split=='train'else (REGIMES if split=='val'else CONDITIONS)
        for kind in kinds:
            local=folder/kind/str(j)
            state=shard(local,task,split,kind,context,model,net,op,x,aug,j,levels)
            assert transfer((local,root/task/kind/str(j)))
            rows.append(dict(setup=setup if kind==kinds[0]else 0.,state=state))
        del x,net,model
        torch.cuda.empty_cache()
    stamp=root/f'slot{slot}.json'
    if not stamp.is_file():
        put(stamp,dict(task=task,slot=slot,levels=list(levels),operator=base,rows=rows,
                      seconds=tick()-start,peak=torch.cuda.max_memory_allocated()))
    if not blind:
        views={UVIEW:'orbit'}if unified else VIEWS
        for view in views:
            if views[view]not in levels:continue
            viewroot=home/view
            viewroot.mkdir(exist_ok=True)
            put(viewroot/stamp.name,dict(source=sha(stamp),version=root.name,view=view,task=task,slot=slot))
    print('done',task,slot,round(tick()-start,3),flush=True)

if __name__=='__main__':
    assert sys.argv[3]in ('development','blind')
    execute(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=='blind',
            tuple(sys.argv[4].split(',')) if len(sys.argv)>4 else LEVELS)
