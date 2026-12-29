"""Matched 75-value acquisition for training angular reconstruction maps.

Every gap and angle sees all training families. Neither family, physical
pitch, instrument precision nor simulator parameters are available to readers.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import numpy as np
from . import archive
from .rim_plan import GAPS,CORE,K,STRIDES,rings,axes,slots,frames_at
from .source import draw
from .span_source import field


@dataclass(frozen=True)
class Pad:
    code:int
    stride:int
    frames:int=3

    def sites(self):
        pts=list(rings(GAPS[self.code//K])[self.code%K])
        return pts+pts[:8]

    def times(self):
        return (-2*self.stride,-self.stride,0)


def packet(a,code,step,dt):
    # 3 external frames + coordinates (lookup code) + two clock readings.
    return torch.cat((a.flatten(1),code.reshape(-1,1),step.reshape(-1,1),
                      dt.reshape(-1,1)),1)


def numerical(u,repeats,seed):
    n,l,h,w=u.shape
    device=u.device
    m=n*repeats
    gen=torch.Generator(device=device).manual_seed(seed)
    def uniform():return torch.rand((m,1),generator=gen,device=device)
    def index(size):return torch.randint(size,(m,1),generator=gen,device=device)
    assert l==11 and h==w and h>108
    xy=torch.tensor(axes()["xy"]-.5,dtype=torch.long,device=device)
    who=torch.arange(n,device=device).repeat_interleave(repeats)[:,None,None]
    code=index(len(xy))
    pitch=1+index(3)
    pts=xy[code[:,0]]
    core=torch.tensor(CORE,device=device).expand(m,16,2)
    pts=torch.cat((pts,core),dim=1)
    i,j=((index(h)+pitch*a)%h for a in pts.unbind(2))
    s=index(2)+1
    last=4+index(7)
    tick=last+torch.cat((-2*s,-s,s*0,s*0-1),1)
    v=u[who,tick[...,None],i[:,None],j[:,None]]
    obs=v[:,:3,:25].flatten(1)
    target=v[:,2,25:]-v[:,3,25:]
    dt=(uniform()*4.6-4.).exp()
    jitter=obs.std(-1,keepdim=True)*(uniform()*9.-12.).exp()
    p=packet(obs+torch.randn(obs.shape,device=device,generator=gen)*jitter,code,s,dt)
    return torch.cat((p,target),1)


def analytic(slot,stage,count,device):
    """Per slot distribute the remainder uniformly over the full factorial."""
    cases=[(i,j,k)for i in range(len(GAPS)*K)for j in STRIDES for k in range(16)]
    gen=torch.Generator().manual_seed(17609000+stage*10+slot)
    rows=[]
    q,e=divmod(count,len(cases))
    for l,c in enumerate(torch.randperm(len(cases),generator=gen).tolist()):
        code,s,kind=cases[c]
        n=q+int(l<e)
        if n==0:break
        seed=1780000000+stage*1000000+slot*100000+c
        a,y,dt=draw(Pad(code,s),n,kind,seed,device)
        p=packet(a[:,:,:25],dt.new_full((n,),code),dt.new_full((n,),s),dt)
        rows.append(torch.cat((p,y[:,0]),1))
    return torch.cat(rows)


@torch.no_grad()
def generate(slot,stage=0,blocks=8,n=32,repeats=128,device="cuda"):
    assert 0<=slot<8 and 0<=stage<12 and 0<blocks<1000
    count=blocks*n*repeats
    root=1750000000+stage*1000000+slot*100000
    samples=[]
    for k in range(blocks):
        u=field(k+slot,n,root+2*k,device)
        samples.append(numerical(u,repeats,root+2*k+1))
    a=analytic(slot,stage,count,device)
    x=torch.stack((a,torch.cat(samples)),dim=1).flatten(0,1)
    assert x.shape==(2*count,94) and torch.isfinite(x).all()
    return x


def views(panel,device="cpu"):
    x=torch.as_tensor(panel["x"],device=device)
    dt=torch.as_tensor(panel["dt"],device=device)
    assert x.shape[1:]==(5,225)and len(x)==len(dt)
    index=slots()
    for i,g in enumerate(GAPS):
        for j in range(K):
            for s in STRIDES:
                y=x[:,frames_at(s)][:,:,index[i,j]]
                z=packet(y,torch.full_like(dt,i*K+j),torch.full_like(dt,s),dt)
                yield g,j,s,z


def shard(folder,slot,stage=0,blocks=8):
    name=f"rows{stage}_{slot}"
    f=folder/(name+".npy")
    p=f.with_suffix(".json")
    if not p.is_file():
        import io
        x=generate(slot,stage,blocks)
        stream=io.BytesIO()
        np.save(stream,x.cpu().numpy(),allow_pickle=False)
        archive.write(f,stream.getvalue())
        archive.put(p,dict(sha=archive.stamp(f),blocks=blocks,rows=len(x),slot=slot,stage=stage))
    doc=archive.get(p)
    assert doc["stage"]==stage and doc["slot"]==slot and doc["blocks"]==blocks
    assert doc["sha"]==archive.stamp(f)
    return f


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.39)
    for i in range(8):print(shard(Path(sys.argv[1]),i),flush=True)
