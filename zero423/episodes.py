"""Read only allowed views. Test labels are not loaded by the trainer."""
from pathlib import Path
import hashlib
import json
import numpy as np


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def require(condition,reason):
    if not condition: raise ValueError(reason)


def open_view(root,task,name):
    p=Path(root)/task/name
    if p.is_dir():
        return {f.stem:np.load(f,mmap_mode="r",allow_pickle=False) for f in p.glob('*.npy')}
    with np.load(p.with_suffix(".npz"),allow_pickle=False) as f:
        return {k:f[k] for k in ('x','y','q','group','mask','weight','episode','core','station_group','weather_cell') if k in f}


def standard(a,mask=None):
    # Blocked double-precision accumulation. Training views have no padding.
    sums=squares=0
    for i in range(0,len(a),32):
        block=np.asarray(a[i:i+32],dtype=np.float64)
        block=block.reshape(-1,a.shape[-1]) if mask is None else block[mask[i:i+32]]
        sums=sums+block.sum(0)
        squares=squares+(block**2).sum(0)
    n=len(a)*a.shape[1] if mask is None else int(mask.sum())
    mu=sums/n
    sd=np.sqrt(np.maximum(0,squares/n-mu**2))
    sd[sd<1e-7]=1.
    return mu.astype('f'),sd.astype('f')


class View:
    def __init__(self,root,task,name,train=None):
        self.task=task
        d=open_view(root,task,name)
        self.x,self.q,self.y,self.groups=[d[k] for k in ('x','q','y','group')]
        self.mask=d.get("mask")
        if self.mask is not None and self.mask.all():self.mask=None
        self.weight=d.get("weight")
        self.core=d.get("core")
        self.stations,self.cells=d.get('station_group'),d.get('weather_cell')
        if self.stations is not None:
            require(task=='LK' and self.stations.shape==self.cells.shape==self.groups.shape,'bad lake clusters')
        self.base,self.name=Path(root)/task,name
        self.n=len(self.x)
        self.din=self.x.shape[-1]
        self.dout=self.y.shape[-1]
        self.Q=self.y.shape[1]
        require(self.n>0 and self.x.ndim==3 and self.y.ndim==3 and self.groups.shape==(self.n,) and
                self.y.shape[0]==self.n and self.q.shape in [(self.Q,2),(self.n,self.Q,2)],'bad view dimensions')
        if self.mask is not None:
            require(self.mask.shape==(self.n,self.Q) and self.mask.any(1).all(),'bad mask')
        if self.weight is not None:
            require(self.weight.shape in ((self.Q,),(self.n,self.Q)) and np.isfinite(self.weight).all()
                    and (self.weight>=0).all(),"invalid weights")
        for a in (self.x,self.q,self.y):
            require(all(np.isfinite(a[i:i+64]).all() for i in range(0,len(a),64)),name+" nonfinite data")
        if train is None:
            require(name=='train','training statistics only')
            self.xm,self.xs=standard(self.x)
            self.ym,self.ys=standard(self.y,self.mask)
            keep=[0,1]
            if task in ('AR','AA','AG','AR0','AF') and self.din>=8:
                keep.extend([2,5,6,7])
                if task in ('AR','AA','AG'):
                    tap=self.x[...,8][self.x[...,7]>.5]
                    require(len(tap)>0,'no external wall readings')
                    self.xm[8],self.xs[8]=tap.mean(),max(tap.std(),1e-6)
            self.xm[keep],self.xs[keep]=0.,1.
        else:
            require((self.din,self.dout)==(train.din,train.dout),'train/evaluation channel mismatch')
            require(not (set(self.groups)&set(train.groups)),'entity overlap')
            self.xm,self.xs,self.ym,self.ys=train.xm,train.xs,train.ym,train.ys

    def observations(self,idx):
        x=(self.x[idx]-self.xm)/self.xs
        if self.task in ('AR','AA','AG'):
            x[...,8]*=x[...,7]
        return x

    def subset(self,idx,k,rng):
        x=self.observations(idx)
        if self.mask is not None:
            require(k>0,'positive train query budget required')
            sel=np.stack([rng.choice(np.flatnonzero(self.mask[i]),k,replace=self.mask[i].sum()<k) for i in idx])
            q=self.q[idx[:,None],sel] if self.q.ndim==3 else self.q[sel]
            y=self.y[idx[:,None],sel]
        elif k>=self.Q or k<=0:
            q=self.q[idx] if self.q.ndim==3 else np.broadcast_to(self.q,(len(idx),self.Q,2)).copy()
            y=self.y[idx]
        else:
            sel=np.stack([rng.choice(self.Q,k,replace=False) for _ in idx])
            q=self.q[idx[:,None],sel] if self.q.ndim==3 else self.q[sel]
            y=self.y[idx[:,None],sel]
        return {'x':x,'q':q,'y':(y-self.ym)/self.ys}


def to_tensor(v,device):
    import torch
    return torch.as_tensor(np.ascontiguousarray(v),dtype=torch.float32,device=device)


def support(train,rng,s,k,device,batch,exclude=None):
    if s<=0:return None
    # A target's own entity cannot appear in its training support.
    if exclude is None:
        idx=rng.choice(train.n,min(train.n,s),replace=False)
        s=len(idx)
    else:
        if len(exclude)*s<train.n//2:
            idx=rng.integers(train.n,size=(len(exclude),s))
            for _ in range(50):
                dup=np.tril(idx[:,:,None]==idx[:,None,:],k=-1).any(axis=2)
                invalid=(train.groups[idx]==exclude[:,None])|dup
                if not invalid.any():break
                idx[invalid]=rng.integers(train.n,size=invalid.sum())
            else:raise ValueError("not enough distinct support cases")
        else:
            pools=[np.flatnonzero(train.groups!=g) for g in exclude]
            s=min(s,min(map(len,pools)))
            require(s>0,'no independent support entity')
            idx=np.stack([rng.choice(pool,s,replace=False) for pool in pools])
        idx=idx.reshape(-1)
    d=train.subset(idx,k,rng)
    return {a:to_tensor(v,device).reshape(-1,s,*v.shape[1:]).expand(batch,-1,-1,-1) for a,v in d.items()}


def batch(train,rng,args,device):
    idx=rng.integers(train.n,size=args.batch)
    example=train.subset(idx,args.queries,rng)
    ctx=support(train,rng,args.support,args.support_points,device,len(idx),train.groups[idx])
    x,q,y=(to_tensor(example[k],device) for k in ('x','q','y'))
    return x,q,ctx,y
