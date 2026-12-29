"""Independent counterfactuals for an equal scalar budget.

Given one simulated reality, each option is a different view of the
same noisy exterior. The noise level uses the common pilot only. The
hidden target always uses the clean last two native frames.
"""
import sys
from pathlib import Path
import io
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import torch
from .aperture import GAPS,N,CORE,COMMON,PRICE,design
from .source import draw
from .span_source import field
from . import archive

WIDTH=COMMON+2+N*PRICE+16


@lru_cache(maxsize=3)
def model(g):
    plans=design(g)
    table=sorted({(i,j)for i,j,t in plans.reshape(-1,3)})
    t=table+[table[-1]]*((-len(table))%33)
    offset=np.array([table.index((i,j))+(k+4)*len(t) for i,j,k in plans.reshape(-1,3)])
    idx=offset.reshape(N,75)
    assert np.all(idx[:,:COMMON]==idx[:1,:COMMON])
    return t,np.concatenate((idx[0,:COMMON],idx[:,COMMON:].ravel()))


@dataclass(frozen=True)
class Padded:
    gap:int

    def sites(self):
        return model(self.gap)[0]

    def times(self):
        return (-4,-3,-2,-1,0)

    @property
    def frames(self):
        return len(self.sites())*5//33


def sample(x,y,dt,g,seed,noise=True):
    n=len(x)
    a=torch.tensor(model(g)[1],device=x.device)
    if noise:
        gen=torch.Generator(device=x.device).manual_seed(seed)
        level=x.index_select(1,a[:COMMON]).std(1,keepdim=True)
        level=level*(9.*torch.rand((n,1),device=x.device,generator=gen)-12.).exp()
        x=x+level*torch.randn(x.shape,device=x.device,generator=gen)
    values=x.index_select(1,a)
    common=values[:,:COMMON]
    assert common.shape==(n,COMMON) and y.shape==(n,16)
    return torch.cat((common,dt.new_full((n,1),GAPS.index(g)),dt,values[:,COMMON:],y),1)


def numerical(u,g,seed,repeats):
    n,l,h,w=u.shape
    gen=torch.Generator(device=u.device).manual_seed(seed)
    m=n*repeats
    def idx(k):
        return torch.randint(k,(m,1),device=u.device,generator=gen)
    pts=torch.tensor(model(g)[0]+list(CORE),device=u.device)
    pitch=idx(3)+1
    who=torch.arange(n,device=u.device).repeat_interleave(repeats)[:,None,None]
    i,j=((idx(h)+pitch*c)%h for c in pts.T)
    clock=idx(l-4)+torch.arange(5,device=u.device)
    raw=u[who,clock[...,None],i[:,None],j[:,None]]
    v=raw[:,:,:-16].flatten(1)
    y=raw[:,4,-16:]-raw[:,3,-16:]
    dt=(torch.rand((m,1),device=u.device,generator=gen)*4.6-4.).exp()
    return sample(v,y,dt,g,seed+1)


def analytic(g,kind,n,seed,device):
    vals,y,dt=draw(Padded(g),n,kind,seed,device,noise=False)
    return sample(vals.flatten(1),y[:,0],dt,g,seed+1)


def choose(batch,action):
    assert batch.shape[1]==WIDTH
    common=batch[:,:COMMON]
    opt=batch[:,COMMON+2:-16].reshape(len(batch),N,PRICE)
    v=opt.gather(1,action[:,None,None].expand(-1,1,PRICE)).squeeze(1)
    code=batch[:,COMMON]*N+action
    return torch.cat((common,v,code[:,None],batch[:,COMMON+1:COMMON+2]),1)


@torch.no_grad()
def generate(stage,slot,blocks=8,n=32,repeats=32,device="cuda"):
    assert 0<=slot<8 and 0<=stage<20 and 0<blocks<1000
    base=1840000000+stage*1000000+slot*100000
    items=[]
    for k in range(blocks):
        q=base+80*k
        u=field(k+slot,n,q,device)
        for i,g in enumerate(GAPS):
            z=q+2+24*i
            x=numerical(u,g,z,repeats)
            a=analytic(g,(k+8*(slot%2)+i*3+stage)%16,n*repeats,z+4,device)
            items.append(torch.stack((a,x),1).flatten(0,1))
    y=torch.cat(items)
    assert y.shape==(blocks*3*2*repeats*n,WIDTH)and torch.isfinite(y).all()
    return y


def materialize(folder,slot,stage=0,blocks=8):
    f=folder/f"data{stage}_{slot}.npy"
    p=f.with_suffix(".json")
    if not p.is_file():
        a=generate(stage,slot,blocks)
        m=io.BytesIO()
        np.save(m,a.cpu().numpy(),allow_pickle=False)
        archive.write(f,m.getvalue())
        archive.put(p,dict(sha=archive.stamp(f),rows=len(a),stage=stage,slot=slot,blocks=blocks))
    r=archive.get(p)
    assert r["stage"]==stage and r["slot"]==slot and r["blocks"]==blocks
    assert archive.stamp(f)==r["sha"]
    return f


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.39)
    stage=int(sys.argv[2])
    for i in range(8):print(materialize(Path(sys.argv[1]),i,stage),flush=True)
