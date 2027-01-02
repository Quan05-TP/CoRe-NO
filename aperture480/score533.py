"""Verify and score the complete sealed OADAT inventory on the cluster.

Keep paired measurements private. Group jobs by array and measurement
condition to amortize reading the same references and masked input cues.
"""
import sys,os,json,time
from pathlib import Path
import numpy as np
import torch
from banks513 import setting
from challenge527 import CONDITIONS
from stage import sha,put
from targets532 import authorize
from ledger529 import stable
from metrics526 import pressure_metrics,bp_metrics,selected_metrics
from fit522 import lookup,select
from spectral import tick

def tensor(p,expected,shape):
    assert sha(p)==expected
    a=np.load(p,mmap_mode='c',allow_pickle=False)
    assert a.dtype==np.float32 and a.shape==shape
    return torch.from_numpy(a)

def verify_files(root,row,kind):
    task=row['task']
    if row['folder']=='native':
        d=root.parent/'native'/task
        meta=d/'test.json'
        assert sha(meta)==row['meta']
        rec=json.loads(meta.read_bytes())
        hashes={'test.npy':rec['sha256']}
        key='test.npy'
        assert kind=='bp'
    else:
        d=root/row['track']/row['folder']/row['token']
        meta=d/'done.json'
        assert sha(meta)==row['meta']
        rec=json.loads(meta.read_bytes())
        hashes=rec['predictions']
        key=kind+'_pred.npy'
    assert stable(hashes)==row['predictions']
    n=int(row['records'])
    pred=tensor(d/key,hashes[key],(n,256,256))
    extra=kind+'_risk.npy'
    risk=tensor(d/extra,hashes[extra],(n,1024)) if extra in hashes else None
    if kind!='bp':assert risk is not None
    return pred,risk

def fetch(root,task,kind,verified):
    count=5000 if task.startswith('s')else 14010
    field='dense' if kind=='bp'else 'pressure'
    rec=verified['arrays'][task][field]
    folder=root/'references'/task
    shape=(count,256,256)
    ref=tensor(folder/(field+'.npy'),rec['sha256'],shape).cuda()
    if kind=='bp':
        sparse=root.parent/'cache'/task/'test'/'sparse.npy'
        sig=json.loads(sparse.with_suffix('.json').read_bytes())['sha256']
        cue=tensor(sparse,sig,shape).cuda()
    else:
        base=select(root.parent,task,'blind527')
        cue=lookup(base,kind,['uncal'])[:,2].float().contiguous()
    assert torch.isfinite(ref).all()and torch.isfinite(cue).all()
    return ref,cue

@torch.no_grad()
def score(t,ref,cue,pred,risk,batch=96):
    assert ref.shape==pred.shape==cue.shape
    full=[]
    for i in range(0,len(ref),batch):
        j=slice(i,min(len(ref),i+batch))
        p,z,c=pred[j].cuda(),ref[j],cue[j]
        assert torch.isfinite(p).all()
        r=None if risk is None else risk[j].cuda()
        if r is not None:assert torch.isfinite(r).all()and (r>=0).all()
        if t=='pressure':
            res=pressure_metrics(p,z,r,c)
            # Extra checks for the effect of projection to [0,1].
            res['unbounded']=(p-z).flatten(1).norm(dim=1)/z.flatten(1).norm(dim=1).clamp_min(1.e-8)
            res['clipped']=((p<0.)|(p>1.)).float().mean((1,2))
        else:
            assert t=='bp'
            res=bp_metrics(p,z)
            if r is not None:res.update(selected_metrics(p-z,p,r,c))
        full.append(res)
    out={k:torch.cat([a[k]for a in full]).cpu().numpy()for k in full[0]}
    for name,a in out.items():
        assert a.shape==(len(ref),)
        if name in ('ssim','psnr'):assert np.isfinite(a[out['degenerate']==0]).all()
        else:assert np.isfinite(a).all(),name
    return out

def groups(rows,slot):
    # One pressure array per host. Partition the settings across devices.
    group='sv' if slot<4 else 'sm'
    # Balance two 5000 and two 14010 BP sets across the two hosts.
    task=('sv','rs','sm','rm')[slot%4]
    take=lambda track,task:[r for r in rows if r['track']==track and r['task']==task]
    items=take('bp',task)
    selected=items[slot//4::2]
    if selected:yield task,'bp',selected
    for kind in CONDITIONS[slot%4::4]:
        yield group,kind,take('pressure',group)

def work(out,slot,root,plan):
    info,rows=authorize(root,plan)
    assert out.parent==root.parent and out!=root and 0<=slot<8
    setting()
    verified=json.loads((root/'references'/'verified.json').read_bytes())
    assert info==verified['authorization']
    start=tick()
    done=[]
    for task,kind,items in groups(rows,slot):
        ref,cue=fetch(root,task,kind,verified)
        for row in items:
            d=out/row['track']/row['folder']/row['token']
            d.mkdir(exist_ok=True,parents=True)
            p=d/(kind+'.npz')
            cfg=d/(kind+'.json')
            params={'entry':row,'kind':kind,'authorization':info}
            if cfg.exists():
                rec=json.loads(cfg.read_bytes())
                assert rec['params']==params and rec['sha256']==sha(p)
            else:
                began=tick()
                v,w=verify_files(root,row,kind)
                result=score(row['track'],ref,cue,v,w)
                with p.with_suffix('.part').open('wb')as f:np.savez(f,**result)
                os.replace(p.with_suffix('.part'),p)
                put(cfg,dict(params=params,sha256=sha(p),elapsed=tick()-began))
                print('scored',slot,row['folder'],row['token'],kind,len(v),round(tick()-began,2),flush=True)
                del v,w,result
            done.append(sha(cfg))
        del ref,cue
        torch.cuda.empty_cache()
    put(out/f'slot{slot}.json',dict(entries=done,authorization=info))
    print('complete',slot,len(done),round(tick()-start,2),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    work(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
