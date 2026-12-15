"""Only the data layer may see labels or withheld sensor values."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch

PUBLIC = ('AR','CY','LDC','HX','EL','PO')
TASKS = PUBLIC + ('Lake','Darcy','Transport')
FOLDS = {'flow':('AR','CY','LDC'), 'thermal':('HX',), 'solid':('EL',), 'elliptic':('PO',)}

def domains(row, testing=False):
    if row['track']=='joint':
        return PUBLIC
    if row['track']=='heldout':
        held = FOLDS[row['task']]
        return held if testing else tuple(t for t in PUBLIC if t not in held)
    return (row['task'],)


class Cases:
    def __init__(self, root, task, part):
        self.paths=sorted((Path(root)/task/part).glob('*.npz'))
        if not self.paths:
            raise FileNotFoundError(f'{task}/{part} empty')
        self.task=task
        self.load=lru_cache(maxsize=4 if part=='test' else 18000)(self._load)

    def _load(self,i):
        with np.load(self.paths[i],allow_pickle=False) as f:
            d={k:f[k] for k in f.files}
        return d

    def __len__(self):
        return len(self.paths)

    def __getitem__(self,i):
        return self.load(i)


def scales(rows):
    def pair(name):
        z=np.concatenate([r[name] for r in rows],0).astype('f8')
        if not len(z):
            return np.zeros(z.shape[1]),np.ones(z.shape[1])
        return z.mean(0),np.maximum(z.std(0),1e-7)
    return (*pair('y'),*pair('sy'))


def support(rows):
    # Permutation invariant first and second moments and spatial cross moments.
    if not rows:
        return np.zeros(32,'f4')
    feats=[]
    for r in rows:
        x,q,y=r['x'],r['q'],r['y']
        v=np.pad(np.arcsinh(y),((0,0),(0,4-y.shape[-1])))
        feats.append(np.r_[np.arcsinh(x).mean(0),np.arcsinh(x).std(0),
                     v.mean(0),v.std(0),(v[:,:,None]*(q[:,None]-.5)).mean(0).ravel()])
    return np.mean(feats,axis=0).astype('f4')


def pack(rows,stats,ctx,device):
    # All minibatches contain one system. No output values are model inputs.
    b=len(rows)
    n=max(len(r['x']) for r in rows)
    l=max(len(r['q']) for r in rows)
    c=rows[0]['y'].shape[1]
    k,t=rows[0]['sy'].shape
    x=np.zeros((b,n,8),'f4')
    xm=np.zeros((b,n),bool)
    q=np.zeros((b,l,2),'f4')
    y=np.zeros((b,l,4),'f4')
    w=np.zeros((b,l),'f4')
    sy=np.zeros((b,k,32),'f4')
    ym,ys,sm,ss=stats
    for i,r in enumerate(rows):
        m,h=len(r['x']),len(r['q'])
        x[i,:m],xm[i,:m]=r['x'],True
        q[i,:h]=r['q']
        y[i,:h,:c]=(r['y']-ym)/ys
        w[i,:h]=r['w']/r['w'].sum()
        sy[i,:,:t]=(r['sy']-sm)/ss
    def vec(v,d,pad=0):
        return np.broadcast_to(np.pad(v,(0,d-len(v)),constant_values=pad),(b,d)).astype('f4')
    batch=dict(x=x,xm=xm,q=q,w=w,sx=np.stack([r['sx'] for r in rows]),
               ctx=vec(ctx,32),cm=vec(np.ones(c),4).astype(bool),
               tm=vec(np.ones(t if k else 0),32).astype(bool),
               ymean=vec(ym,4),ystd=vec(ys,4,1),smean=vec(sm,32),sstd=vec(ss,32,1))
    def tensor(a):
        return torch.as_tensor(a if a.dtype==bool else a.astype('f4',copy=False)).to(device)
    return {key:tensor(v) for key,v in batch.items()},tensor(y),tensor(sy)


def reveal(batch,sy,mask,acquisition=False):
    return dict(batch,mask=mask,sy=sy.masked_fill(~mask[...,None],0),acquisition=acquisition)


def uniform(sy,count=16):
    b,k=sy.shape[:2]
    mask=sy.new_zeros((b,k),dtype=torch.bool)
    if k and count:
        mask[:,::max(1,k//count)]=True
    return mask


def select_support(data,count,skip=()):
    used=set(skip)
    rows=[]
    if count:
        for r in data:
            key=str(r['group'])
            if key not in used:
                used.add(key)
                rows.append(r)
                if len(rows)==count: break
        if len(rows)!=count:
            raise ValueError('too few independent support objects')
    return rows


class Stream:
    def __init__(self,root,tasks,device):
        self.device=device
        self.tasks=tasks
        self.train={t:Cases(root,t,'train') for t in tasks}
        self.val={t:Cases(root,t,'val') for t in tasks}
        self.norm={t:scales(self.train[t]) for t in tasks}

    def sample(self,seed,step,meta):
        rng=np.random.default_rng([seed,step,129])
        task=str(rng.choice(self.tasks))
        data=self.train[task]
        indices=rng.integers(len(data),size=8)
        cases=[data[int(i)] for i in indices]
        ctx=[]
        if meta:
            count=int(rng.choice([0,16,64]))
            if count:
                offset=int(rng.integers(len(data)))
                order=(data[(i+offset)%len(data)] for i in range(len(data)))
                ctx=select_support(order,count,[str(r['group']) for r in cases])
        stats=self.norm[task]
        if meta:
            stats=scales(ctx) if ctx else identity(stats,task)
        b,y,sy=pack(cases,stats,support(ctx),self.device)
        k=sy.shape[1]
        perm=np.argsort(rng.random((8,k)),axis=1)
        sizes=rng.choice([0,1,2,4,8,15],size=(8,1))
        rank=torch.as_tensor(perm,device=self.device)
        j=torch.as_tensor(sizes,device=self.device)
        return b,y,sy,rank<j,rank==j


def identity(stats,task=None):
    # Fixed engineering units, independent of any target data moments.
    ym,ys,sm,ss=tuple((np.ones_like if i%2 else np.zeros_like)(a) for i,a in enumerate(stats))
    if task=='AR':
        ys[:]=[50,50,2500,.01]
        ss[:]=2500
    return ym,ys,sm,ss
