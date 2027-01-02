"""Cross-fitted training features and untouched validation predictions.

Write only observation-derived arrays, plus calibration choices for audits.
There is no test branch in the development launcher.
"""
from pathlib import Path
import sys,time,os,json
import numpy as np
import torch
from ambiguity513 import fields
from profiles512 import SALT,REGIMES,Profile,sample
from calcheck import fit
from stage import put,sha
from spectral import tick
from profile_calibration import spectra

CHANNELS={'untouched':4,'free':4,'profile':4,'common':5,'risks':6}
SIZES={'train':14000,'val':1000,'test':5000}
NF=320

def setting():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(1)

def training_source(src,j):
    # Entire complement. Order and split independent of values.
    idx=torch.arange(len(src),device=src.device)
    own=(idx%4)==j
    assert own.sum()==3500
    return src[~own,:,:64].contiguous()

def indices(z,j):
    return torch.arange(j,len(z),4,device=z.device)

def pack(dst,op,profile,z,split,j,kind,salt,n=12):
    ids=indices(z,j)
    assert len(ids)*4==SIZES[split]
    dst.mkdir(parents=True,exist_ok=True)
    q=dst/'done.json'
    if q.is_file():
        summary=json.loads(q.read_bytes())
        assert (kind,salt,n)==(summary['kind'],summary['salt'],summary['sketch'])
        assert all(sha(dst/k)==v for k,v in summary['hashes'].items())
        return summary
    timer=tick()
    maps={}
    stats={}
    for key,c in CHANNELS.items():
        maps[key]=np.lib.format.open_memmap(dst/(key+'.part'),mode='w+',dtype='float16',
                  shape=(len(ids),c,256,256))
    count=0
    compute=0.
    for ii in ids.split(96):
        inp=sample(z[ii],ii,kind,salt)
        now=tick()
        fields0,stat=fields(op,profile,inp,n=n)
        compute+=tick()-now
        for k,x in fields0.items():
            assert x.abs().max()<65504.,(kind,k,count)
            a=x.half().cpu().numpy()
            maps[k][count:count+len(a)]=a
        for key,a in stat.items():stats.setdefault(key,[]).append(a.cpu().numpy())
        count+=len(ii)
        if count==len(ii) or count%960==0:
            print('saved',kind,count,len(ids),round(compute,3),round(tick()-timer,3),flush=True)
    assert count==len(ids)
    for mm in maps.values():mm.flush()
    del mm,maps
    paths={}
    for key in CHANNELS:
        v=dst/(key+'.npy')
        os.replace(dst/(key+'.part'),v)
        paths[v.name]=sha(v)
    meta={k:np.concatenate(a) for k,a in stats.items()}
    assert all(np.isfinite(a).all() for a in meta.values())
    with (dst/'record.npz').open('wb')as f:np.savez(f,ids=ids.cpu().numpy(),**meta)
    paths['record.npz']=sha(dst/'record.npz')
    summary=dict(split=split,shard=j,rows=count,kind=kind,salt=salt,compute=compute,
                 elapsed=tick()-timer,hashes=paths,sketch=n)
    put(q,summary)
    return summary

@torch.no_grad()
def run(root,slot):
    setting()
    st=tick()
    home=root.parent
    task='sv' if slot<4 else 'sm'
    j=slot%4
    op,_,_=fit(home,task,NF,.04,0)
    print('operator',task,slot,round(tick()-st,2),flush=True)
    src=spectra(home,NF,task,'train').contiguous()
    assert len(src)==14000
    t=tick()
    source=training_source(src,j)
    tr=Profile(source,n=6500)
    ref=Profile(src[:,:,:64])
    print('source',task,slot,round(tick()-t,2),flush=True)
    val=spectra(home,NF,task,'val').contiguous()
    rows=[]
    # Smoke-test a paired validation shard before filling a large training bank.
    for kind in ('clean','training')+REGIMES[1:]:
        training=kind=='training'
        split='train' if training else 'val'
        location=root/task/kind/str(j)
        y=src if training else val
        row=pack(location,op,tr if training else ref,y,split,j,kind,SALT[split])
        rows.append(row)
        print('sealed',task,slot,kind,row['rows'],round(row['elapsed'],3),round(tick()-st,2),flush=True)
    put(root/f'slot{slot}.json',dict(slot=slot,task=task,meta=rows,seconds=tick()-st,
                                    gpu_peak=torch.cuda.max_memory_allocated()))
    print('done',task,slot,round(tick()-st,2),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
