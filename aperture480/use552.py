"""Uniform input interface for classical and learned response profiles."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from evidence551 import BANK,HELD,VIEWS as BASE_VIEWS,PRIMARY,source_for,UVIEW
from fit522 import select,lookup,metadata,Pair,run,CHANNELS
from lag545 import read,factory
from banks513 import NF
from stage import sha

COMMON='candidate521'
TEST='blind527'
VIEWS={**BASE_VIEWS,UVIEW:'orbit'}
CHANNELS.update({k:4 for k in VIEWS.values()})

def sources(view,split):
    assert view in (COMMON,*VIEWS)
    test=split=='test'
    names=[TEST if test else COMMON]
    if view in VIEWS:names.append(source_for(view,test))
    return names

def stamps(home,task,view,kind,split):
    return [sha(home/f/task/kind/str(j)/'done.json')for f in sources(view,split) for j in range(4)]

def added(home,task,kind,split,view,n):
    base=home/source_for(view,split=='test')/task
    key=VIEWS[view]
    u=lookup(base,kind,[key])
    assert u.shape==(n,4,256,256)
    z=torch.empty(n,64*NF,device='cuda',dtype=torch.float32)
    for j in range(4):
        folder=base/kind/str(j)
        record=json.loads((folder/'done.json').read_bytes())
        assert record['task']==task and record['kind']==kind and record['split']==split
        assert record['shard']==j and record['rows']==n//4
        assert record['context']['fold']==(j if split=='train'else 4)
        assert record['context']['donors']==(10500 if split=='train'else 14000)
        if split=='test':assert all(k not in record for k in ('routes','wave','gate'))
        p=folder/'record.npz'
        assert record['hashes']['record.npz']==sha(p)
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],np.arange(j,n,4))
            a=f[key]
            assert a.dtype==np.float32 and np.isfinite(a).all()and a.shape==(n//4,64*NF)
            z[j::4]=torch.from_numpy(a).cuda()
    return u,z

def replace(h,v,z):
    # The base tensor must be freshly allocated for each variant or reused
    # only after predictions for the previous variant have been serialized.
    assert h.ndim==4 and h.shape[1]==20
    assert z.shape==h[:,12:16].shape
    h[:,12:16].copy_(z)
    return Pair(h,v)

def for_view(home,task,view):
    def load(path,kind,mode,scale=None):
        if mode=='rawnet':
            assert view==COMMON
            split='train'if kind=='expanded'else 'val'
            v=raw_observation(home,task,split,kind)
            if scale is None:scale=v.square().mean(0,keepdim=True).sqrt().clamp_min(.00001)
            cue=lookup(path,kind,['uncal'])[:,2].float()if split=='val'else None
            return (v/scale).clamp(-15.,15.),cue,scale
        if view==COMMON:return read(path,kind,mode,scale)
        assert view in VIEWS and path.name==task
        split='train' if kind=='expanded'else 'val'
        cache=select(home,task,COMMON)
        a=lookup(cache,kind,['uncal'])
        n=len(a)
        h=torch.empty((n,20,256,256),dtype=a.dtype,device=a.device)
        h[:,:4].copy_(a)
        del a
        for k,off in (('timing',4),('filter',8),('witness',16)):
            h[:,off:off+4].copy_(lookup(cache,kind,[k]))
        v=metadata(cache,kind,'aux',n)
        # Avoid simultaneously holding another 20-channel feature bank.
        a,m=added(home,task,kind,split,view,n)
        if scale is None:scale=m.square().mean().sqrt().clamp_min(.00001)
        pair=replace(h,torch.cat((v,m),1),a)
        return pair,h[:,2].float(),scale
    return load

def raw_observation(home,task,split,kind):
    from project521 import expand
    from spectral import real
    from profile_calibration import spectra
    from profiles512 import sample,SALT,REGIMES
    from challenge527 import perturb,CONDITIONS
    assert split in ('train','val','test')
    x=spectra(home,NF,task,split).contiguous()
    ids=torch.arange(len(x),device=x.device)
    if split=='train':
        assert kind=='expanded'
        y=expand(x)
    elif split=='val':
        assert kind in REGIMES
        y=sample(x,ids,kind,SALT[split])
    else:
        assert kind in CONDITIONS
        y=perturb(x,ids,kind,SALT[split])
    v=real(y)
    assert v.shape==(len(x),NF*64) and torch.isfinite(v).all()
    return v

def fit(root,virtual,view,arm,seed,steps,seconds,lr=.00045,charge_setup=False):
    task='sv' if virtual<4 else 'sm'
    if view!=COMMON:assert arm in ('full-lpd','path','full-corrected','full-plpd','path-free','lag')
    coefficient=.08 if arm=='path' else (1. if arm.startswith('lag')else 0.)
    run(root,virtual,arm,seed,steps,seconds,width=40,depth=2,lr=lr,coefficient=coefficient,
        folder=view,loader=for_view(root.parent,task,view),factory=factory,charge_setup=charge_setup)

if __name__=='__main__':
    root,j=Path(sys.argv[1]),int(sys.argv[2])
    jobs=sys.argv[3].split(',')
    assert len(jobs)==4
    view,arm=jobs[j%4].split('/')
    # Pilot folders need to be accessible from the shared home directory.
    dest=root.parent/(root.name+'_'+view)
    dest.mkdir(exist_ok=True)
    fit(dest,j,view,arm,int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]))
