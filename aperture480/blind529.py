"""Sealed-input inference for both OADAT tasks, with no test target loader.

Write one complete output archive per trained model. Run the scorer only
after a public commitment to all method hashes, the split and the protocol.
"""
from pathlib import Path
import sys,time,json,os
import torch
import numpy as np
from stage import sha,put
from banks513 import setting,REGIMES
from fit522 import MODES,KINDS,FIELDS,network,pack,select
from metrics526 import predicted_risk
from challenge527 import CONDITIONS
from contexts524 import get
from bp525 import candidates
from arcs543 import factory as image_factory
from lag545 import read as pressure_input,factory as pressure_net
from restoration import Image
from contexts516 import Omni,ctx16,patch
from sources import check
from spectral import tick

def load_verified(folder,token):
    assert Path(token).name==token and Path(token).suffix==''
    cfg=folder/(token+'.json')
    rec=json.loads(cfg.read_bytes())
    assert rec['task'] in ('sv','sm','rs','rm') and token.startswith(rec['task']+'_')
    assert rec['weights']==sha(cfg.with_suffix('.pt'))
    assert rec['outputs']==sha(cfg.with_suffix('.npz'))
    return rec,cfg

def digest(root):
    return {p.name:sha(p) for p in sorted(root.glob('*.npy'))}

def is_complete(root,spec,split):
    stamp=root/'done.json'
    if not stamp.exists():return False
    state=json.loads(stamp.read_bytes())
    assert state['spec']==spec and state['split']==split and state['predictions']==digest(root)
    return True

def array(path,arr):
    assert arr.dtype==torch.float32 and torch.isfinite(arr).all()
    dest=path.with_suffix('.npy')
    with path.with_suffix('.writing').open('wb')as f:np.save(f,arr.cpu().numpy(),allow_pickle=False)
    os.replace(path.with_suffix('.writing'),dest)
    return sha(dest)

def restore(model,source):
    # There must be a one-to-one match. Skip any fallback to another seed.
    model.load_state_dict(torch.load(source,map_location='cpu',weights_only=True),strict=True)
    return model.eval()

def fold_index(home,task,split,field):
    p=home/'cache'/task
    rec=json.loads((p/split/(field+'.json')).read_bytes())
    cfg=json.loads((p/'split.json').read_bytes())
    n=len(cfg[split]['indices'])
    assert n==rec['shape'][0]
    return dict(n=n,split=sha(p/'split.json'),observed=rec['sha256'])

@torch.no_grad()
def process_raw(home,dst,rec,cfg,split):
    from use552 import COMMON,added,stamps as provenance,replace,raw_observation
    task=rec['task']
    arm=rec['arm']
    assert task in ('sv','sm')
    inp=fold_index(home,task,split,'signal')
    kinds=REGIMES if split=='val'else CONDITIONS
    bank=COMMON if split=='val'else 'blind527'
    cache=select(home,task,bank)
    with np.load(cfg.with_suffix('.npz'),allow_pickle=False)as f:
        scale=None if 'scale' not in f.files else torch.from_numpy(f['scale']).cuda()
    model=restore(pressure_net(home,task,arm,rec['width'],rec['depth'],scale),cfg.with_suffix('.pt'))
    times={}
    stamps={}
    for kind in kinds:
        stamps[kind]=[]
        for j in range(4):
            path=cache/kind/str(j)/'done.json'
            meta=json.loads(path.read_bytes())
            assert meta['split']==split and meta['kind']==kind
            if split=='test':assert 'wave' not in meta
            stamps[kind].append(sha(path))
        if arm=='rawnet':
            assert rec['bank']==COMMON
            x=(raw_observation(home,task,split,kind)/scale).clamp(-15.,15.)
            cue=None
        else:x,cue,_=pressure_input(cache,kind,arm,scale)
        if rec['bank']!=COMMON:
            alt,m=added(home,task,kind,split,rec['bank'],inp['n'])
            x=replace(x.x,torch.cat((x.v[:,:13],m),1),alt)
            stamps[kind]=provenance(home,task,rec['bank'],kind,split)
            del m,alt
        assert len(x)==inp['n']
        start=tick()
        p=[]
        risk=[]
        for sample in x.split(24):
            pred,_,edge=model(sample.float())
            p.append(pred)
            risk.append(predicted_risk(edge))
        p=torch.cat(p).float()
        risk=torch.cat(risk).float()
        times[kind]=tick()-start
        assert p.shape==cue.shape==(inp['n'],256,256)and risk.shape==(inp['n'],1024)
        array(dst/(kind+'_pred'),p)
        array(dst/(kind+'_risk'),risk)
        print('predict',cfg.stem,kind,len(p),round(times[kind],3),flush=True)
        del x,p,risk,cue
    return dict(inputs=inp,transforms=stamps,inference=times)

@torch.no_grad()
def process_bp(home,dst,rec,cfg,split):
    task=rec['task']
    method=rec.get('method',rec.get('arm'))
    inp=fold_index(home,task,split,'sparse')
    x=get(home,task,split,'sparse').cuda()
    risk=[]
    pred=[]
    if method=='omni16':
        check(home/'upstream','omni')
        sys.path.insert(0,str(home/'upstream'/'omni'))
        # Only training targets are used as context.
        a,b=[get(home,task,'train',k).cuda() for k in ('sparse','dense')]
        model=Omni()
        inp['context']=rec['source'][:2]
    elif 'method' in rec:
        assert method in ('deep','unet','naf','res')
        model=Image(method)
    else:
        z,inp['candidate_hash']=candidates(home,task,split)
        assert len(z)==len(x)
        model=image_factory(method,rec['width'],rec['depth'])
    model=restore(model.cuda().to(memory_format=torch.channels_last),cfg.with_suffix('.pt'))
    step=6 if method=='omni16'else 16
    start=tick()
    for i in range(0,len(x),step):
        q=x[i:i+step]
        if 'method' in rec:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if method=='omni16':
                    p=patch(model(q[:,None],ctx16(task,a,b,len(q))))
                else:p=model(q[:,None],None)[:,0]
        else:
            p,score,_=model(q,z[i:i+step].float())
            risk.append(predicted_risk(score[:,1]))
        pred.append(p.float())
    pred=torch.cat(pred)
    dt=tick()-start
    assert pred.shape==x.shape==(inp['n'],256,256)
    array(dst/'bp_pred',pred)
    if risk:array(dst/'bp_risk',torch.cat(risk))
    print('predict',cfg.stem,len(pred),round(dt,3),flush=True)
    return dict(inputs=inp,inference={'bp':dt})

def launch(root,spec,split='test'):
    setting()
    assert split in ('val','test')
    assert set(spec)=={'track','folder','token','weights'}
    assert spec['track']in ('bp','pressure')
    assert Path(spec['folder']).name==spec['folder'] and spec['folder'].isidentifier()
    home=root.parent
    folder=home/spec['folder']
    rec,cfg=load_verified(folder,spec['token'])
    assert rec['weights']==spec['weights']
    dst=root/spec['track']/spec['folder']/spec['token']
    dst.mkdir(parents=True,exist_ok=True)
    if is_complete(dst,spec,split):return
    start=tick()
    reader=process_bp if spec['track']=='bp' else process_raw
    details=reader(home,dst,rec,cfg,split)
    elapsed=tick()-start
    details.update(spec=spec,split=split,training_record=sha(cfg),predictions=digest(dst),elapsed=elapsed)
    put(dst/'done.json',details)
    print('sealed',spec['folder'],spec['token'],round(elapsed,3),flush=True)
    torch.cuda.empty_cache()

def run(folder,slot,manifest,split):
    data=json.loads(manifest.read_bytes())
    for item in data['jobs'][str(slot)]:
        launch(folder,item,split)
    print('complete',slot,flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
