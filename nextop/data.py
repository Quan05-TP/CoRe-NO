"""Fixed, group-disjoint pilot panels for external-input reconstruction.

Only Atlas train/val objects and the optional dense HXN/LDN development views
are readable here. The synthetic holdout has a separate, explicit entry point.
The caller must remove 'y' from each batch before sending it to a predictor.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from atlas import episodes


DATA_SEED = 20261218
SYNTHETIC = ('Coated','Pulse')
TASKS = (*episodes.TASKS,*SYNTHETIC)
CENTERS = {'HX':('HXN',627),'LDC':('LDN',841)}
CAP = 256


def _check(ok,message):
    if not ok:
        raise ValueError(message)


def _count(count):
    _check(isinstance(count,(int,np.integer)) and not isinstance(count,(bool,np.bool_))
           and count>0,'expected a positive sample count')
    return int(count)


def _group(value):
    scalar = np.asarray(value)
    _check(scalar.shape==() and scalar.dtype.kind in 'USiu','invalid group')
    key = str(scalar.item())
    _check(key!='','empty group')
    return key


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _center(q):
    return np.max(np.abs(q-.5),axis=-1)<=np.sqrt(.2)/2


@lru_cache(maxsize=32)
def _cover(raw):
    """Farthest-point coverage in the geometry alone, returned in source order."""
    z = np.frombuffer(raw,dtype='<f4').reshape(-1,2).astype('f8')
    chosen = np.empty(CAP,dtype=np.int64)
    nearest = np.full(len(z),np.inf)
    j = np.lexsort((z[:,1],z[:,0]))[0]
    for i in range(CAP):
        chosen[i] = j
        d = z-z[j]
        np.minimum(nearest,np.einsum('ij,ij->i',d,d),out=nearest)
        nearest[j] = -1.
        j = int(nearest.argmax())
    return np.sort(chosen)


def _indices(x):
    return _cover(np.ascontiguousarray(x[:,:2],dtype='<f4').tobytes())


def _drivers(x):
    x = np.asarray(x,dtype='f4')
    _check(x.ndim==2 and len(x)>0 and 2<=x.shape[1]<=8 and np.isfinite(x).all(),
           'invalid external drivers')
    return np.pad(x,((0,0),(0,8-x.shape[1]))) if x.shape[1]!=8 else x


def _row(item,*,full=False):
    """Whitelist fields. Never decode any candidate histories or extra targets."""
    x = _drivers(item['x'])
    q = np.asarray(item['q'],dtype='f4')
    w = np.asarray(item['w'],dtype='f4')
    _check(q.ndim==2 and q.shape[1]==2 and len(q)>0 and np.isfinite(q).all(),
           'invalid query geometry')
    _check(w.shape==(len(q),) and np.isfinite(w).all() and w.min()>=0 and
           np.isfinite(w.sum()) and w.sum()>0,'invalid integration weights')
    if len(x)>CAP:
        x = x[_indices(x)]
    ids = _indices(q) if len(q)>CAP and not full else None
    y = np.asarray(item['y'],dtype='f4')
    _check(y.ndim==2 and y.shape[0]==len(q) and 1<=y.shape[1]<=4 and np.isfinite(y).all(),
           'invalid field labels')
    if ids is not None:
        # Transfer quadrature mass to the nearest retained node. Source weights
        # can be unequal and have no influence on which nodes are selected.
        sampled = q[ids]
        mass = np.zeros(len(ids),dtype=float)
        for a in range(0,len(q),1024):
            delta = q[a:a+1024,None,:]-sampled[None,:,:]
            j = np.einsum('ijk,ijk->ij',delta,delta).argmin(1)
            mass += np.bincount(j,weights=w[a:a+1024],minlength=len(ids))
        q,y,w = sampled,y[ids],mass.astype('f4')
    return dict(group=_group(item['group']),x=x,q=q,y=y,w=w,
                sx=np.empty((0,2),'f4'),sy=np.empty((0,1),'f4'))


def _atlas(root,task,part,count,exclude=()):
    _check(task in episodes.TASKS and part in ('train','val'),'invalid Atlas panel')
    path = root/task/part
    _check(not path.is_symlink(),'linked panel directory')
    # Salt filenames, not fields. CY windows and the two twin worlds thus
    # compete in a reproducible order without systematically taking window 0.
    prefix = f'{DATA_SEED}|{task}|{part}|'
    paths = sorted(path.glob('*.npz'),key=lambda p:_hash(prefix+p.name))
    seen = set(exclude)
    rows = []
    for p in paths:
        _check(not p.is_symlink(),'linked object')
        with np.load(p,allow_pickle=False) as f:
            key = _group(f['group'])
            if key in seen:
                continue
            r = _row(f)
        if task in CENTERS:
            _check(not _center(r['q']).any(),'central labels in peripheral split')
        seen.add(key)
        rows.append(r)
        if len(rows)==count:
            break
    _check(rows,'no independent objects in '+str(path))
    return rows


def _dense(path,task,count,atlas_root):
    """Reproduce fieldcv.hxldc_center.load on the shared development cohort."""
    _check(not path.is_symlink(),'linked development archive')
    with np.load(path,allow_pickle=False) as data:
        x,q,groups = data['x'],data['q'],data['group']
        _check(x.ndim==3 and q.ndim==2 and q.shape[-1]==2 and groups.shape==(len(x),)
               and len(x)>0 and len(np.unique(groups))==len(groups),'invalid center objects')
        take = _center(q)
        _check(take.sum()==CENTERS[task][1],'changed development geometry')
        order = sorted(range(len(groups)),key=lambda i:_hash('dense_v1|'+str(groups[i])))[:count]
        y = data['y']
        _check(y.ndim==3 and y.shape[:2]==(len(x),len(q)),'invalid center labels')
        rows = []
        for i in order:
            # Atlas public_prior.mimo preserves source order and pads to 8.
            p = atlas_root/task/'val'/f'{i:05d}.npz'
            _check(not p.is_symlink() and not p.parent.is_symlink(),'linked validation file')
            with np.load(p,allow_pickle=False) as sparse:
                _check(_group(sparse['group'])==_group(groups[i]) and
                       np.array_equal(_drivers(x[i]),_drivers(sparse['x'])),
                       'center and Atlas validation objects disagree')
            rows.append(_row(dict(x=x[i],q=q[take],w=np.ones(take.sum()),
                                  group=groups[i],y=y[i,take]),full=True))
    return rows


def _generated(task,split,seed,count):
    from . import synthetic
    _check(task in SYNTHETIC and task in synthetic.TASKS,'unknown synthetic task')
    rows = [_row(item,full=split=='test') for item in synthetic.generate(task,split,seed,count)]
    _check(len(rows)==count and len({r['group'] for r in rows})==count,
           'incomplete synthetic panel or duplicate group')
    return rows


def _packed(rows,stats,device):
    _check(all(r['y'].shape[1]==len(stats[0]) for r in rows),'output channels changed')
    b,y,sy = episodes.pack(rows,stats,episodes.support([]),device)
    return dict(b,sy=sy,mask=episodes.uniform(sy,0),y=y)


def _summary(part,rows):
    groups = [r['group'] for r in rows]
    group_sha = _hash(json.dumps(groups,sort_keys=True,indent=2)+'\n')
    # Include role, shape and row boundaries. An input-only checksum can be
    # compared independently of attached labels and hidden sensor archives.
    h = hashlib.sha256()
    labels = hashlib.sha256()
    for r in rows:
        for name in ('x','q','w','y'):
            arr = np.ascontiguousarray(r[name],dtype='<f4')
            digest = labels if name=='y' else h
            digest.update((name+str(arr.shape)).encode())
            digest.update(arr.tobytes())
    data = dict(count=len(rows),groups_sha256=group_sha,inputs_sha256=h.hexdigest(),
                labels_sha256=labels.hexdigest(),sha256=_hash(group_sha+h.hexdigest()+labels.hexdigest()),
                x_range=[min(len(r['x']) for r in rows),max(len(r['x']) for r in rows)],
                q_range=[min(len(r['q']) for r in rows),max(len(r['q']) for r in rows)])
    return {part+'_'+key:value for key,value in data.items()}


def get_data(root,task,device,seed=DATA_SEED,*,train_count=512,val_count=96,validation='auto'):
    """Return packed train, validation and JSON metadata. Seed is a model seed.

    DATA_SEED fixes all sampling for the pilot. Counts are independent-object
    upper bounds. Use validation='center' to require a dense HX or LDC panel.
    """
    del seed
    train_count,val_count = _count(train_count),_count(val_count)
    _check(task in TASKS and validation in ('auto','center','outer'),'unknown task or validation')
    _check(validation!='center' or task in CENTERS,'center view requires HX or LDC')
    if task in SYNTHETIC:
        train = _generated(task,'train',DATA_SEED,train_count)
        val = _generated(task,'val',DATA_SEED,val_count)
        layout = 'synthetic'
    else:
        root = Path(root)
        _check(not (root/task).is_symlink(),'linked task directory')
        dense = None
        if task in CENTERS and validation!='outer':
            dense = Path(os.environ.get('NEXTOP_CENTER_ROOT') or root)/CENTERS[task][0]/'val.npz'
        if dense is not None and (validation=='center' or dense.is_file()):
            val = _dense(dense,task,val_count,root)
            layout = 'center'
        else:
            val = _atlas(root,task,'val',val_count)
            layout = 'outer' if task in CENTERS else 'atlas'
        train = _atlas(root,task,'train',train_count,{r['group'] for r in val})
    _check({r['group'] for r in train}.isdisjoint(r['group'] for r in val),
           'training and validation groups overlap')
    stats = episodes.scales(train)
    meta = dict(task=task,data_seed=DATA_SEED,validation=layout,channels=len(stats[0]),
                observation='external x and query geometry only',sensors=0,
                target_observations=0,train_labels='supervision and normalization',
                val_labels='development scoring only',group_overlap=0,max_windows_per_group=1,
                **_summary('train',train),**_summary('val',val))
    return _packed(train,stats,device),_packed(val,stats,device),meta


def get_synthetic_test(task,device,train_batch,*,seed=DATA_SEED,count=96):
    """Generate a fresh synthetic holdout. No filesystem-backed test route."""
    from . import synthetic
    _check(task in SYNTHETIC,'synthetic holdout only')
    count = _count(count)
    cm = train_batch['cm']
    _check(len(cm)>0 and bool(cm[:,0].all()) and not bool(cm[:,1:].any()),
           'synthetic task needs one channel')
    mu,sd = (train_batch[k][0,:1].detach().cpu().double().numpy() for k in ('ymean','ystd'))
    _check(np.isfinite(mu).all() and np.isfinite(sd).all() and np.all(sd>0),'invalid training scales')
    rows = _generated(task,'test',seed,count)
    meta = dict(task=task,data_seed=int(seed),sensors=0,target_observations=0,
                regimes=[synthetic.regime('test',i) for i in range(count)],
                test_labels='synthetic holdout scoring only',**_summary('test',rows))
    return _packed(rows,(mu,sd,np.zeros(1),np.ones(1)),device),meta
