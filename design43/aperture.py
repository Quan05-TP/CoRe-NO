"""Prefix contrasts, reference sites and the original fixed instrument."""
import numpy as np
import torch
from torch import nn
from . import laboratory as L


def layout():
    s=L.rolls.Layer(13000.,.005,"cpu")
    loc=L.geometry(s).cpu().numpy()[:355]
    old=L.O.M.make(s,20)[1][:75].cpu().numpy()
    index={tuple(t):j for j,t in enumerate(loc[:75])}
    back=[index[tuple(t)]for t in old]
    assert sorted(back)==list(range(75)) and np.array_equal(loc[back],old)
    p,c=loc[:67],loc[67:]
    # Use each site's latest value if installed and a nearby report otherwise.
    d=((c[:,None,:2]-p[None,:,:2])**2).sum(-1)
    index=np.argmin(d-.15*p[None,:,2],1)
    assert ((d[np.arange(288),index]==0)==(np.arange(288)<8)).all()
    assert (p[index[:8],2]==-1).all()
    return np.array(back),p,c,index


def operators(pos):
    out=[]
    for diff in ((0,0,1),(1,0,0),(0,1,0)):
        axis=np.asarray(diff)
        index={tuple(t):j for j,t in enumerate(pos)}
        a=[]
        for j,p in enumerate(pos):
            ids=[index.get(tuple(p-i*axis))for i in range(4)]
            b=np.zeros(len(pos))
            b[j]=1.
            a.append(np.diff(np.eye(len(pos))[ids[:2]],axis=0)[0]*-1 if ids[1] is not None else b*0.)
        diff1=np.stack(a).T
        valid=diff1.any(0)
        out.append(diff1[:,valid])
        # Higher differences are available only for a full stencil.
        for order in (2,3):
            z=[]
            for p in pos:
                ids=[index.get(tuple(p-i*axis))for i in range(order+1)]
                if None not in ids:z.append(np.diff(np.eye(len(pos))[ids],n=order,axis=0)[0]*((-1)**order))
            if len(z):out.append(np.stack(z).T)
    return out


def rms(x):
    return x.square().mean(-1,keepdim=True).clamp_min(1.e-32).sqrt()


class Encode(nn.Module):
    def __init__(self):
        super().__init__()
        back,p,c,idx=layout()
        self.register_buffer("back",torch.tensor(back,dtype=torch.long))
        self.register_buffer("index",torch.tensor(idx,dtype=torch.long))
        maps=operators(p)
        self.sizes=[67]+[q.shape[1]for q in maps]
        k=len(self.sizes)
        self.signed=sum(self.sizes)
        self.even=self.signed+k
        cat=np.concatenate([np.eye(67)]+maps,1)
        self.register_buffer("op",torch.tensor(cat,dtype=torch.float32))
        w=np.eye(k)[np.repeat(np.arange(k),self.sizes)]
        self.register_buffer("pool",torch.tensor(w/np.asarray(self.sizes),dtype=torch.float32))
        self.register_buffer("ids",torch.tensor(w.argmax(1),dtype=torch.long))
        self.register_buffer("old",torch.tensor((np.arange(288)<8)[None]))

    def forward(self,x):
        avg=x.mean(-1,keepdim=True)
        levels=x-avg
        obs=levels@self.op
        energy=(obs.square()@self.pool).clamp_min(1.e-30).sqrt()
        unit=energy[:,:1]
        delta=energy[:,1:2]
        amp=delta+.015*unit
        norm=energy+.001*unit
        signed=obs/norm.index_select(1,self.ids)
        log=(norm/unit).log()
        even=torch.cat([log,signed.abs()-.75],1)
        # Repeat sites have temporal innovations. Free sites carry level contrasts.
        ref=x.index_select(1,self.index)
        scale=torch.where(self.old,amp,unit)
        return signed,even,amp,ref,scale
