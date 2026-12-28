"""Train and choose time horizons on independent source realizations."""
from dataclasses import dataclass
import random
import math
import torch
from .simulation import Solver
from .geometry import CORE
from .source import draw
from .span import LAYOUTS,dataset

@dataclass(frozen=True)
class History:
    layout: object
    frames: int = 7

    def sites(self):
        return self.layout.sites()

    def times(self):
        return tuple(range(-6,1))


def sample(q,layout,seed,repeats=10):
    device=q.device
    n,nt,h,w=q.shape
    assert nt==11 and h==w and h>108
    gen=torch.Generator(device=device).manual_seed(seed)
    def idx(k):
        return torch.randint(k,(n,repeats,1),generator=gen,device=device)
    def uniform():
        return torch.rand(n*repeats,1,generator=gen,device=device)
    pitch=1+idx(3)
    x,y=idx(h),idx(w)
    last=6+idx(5)
    rows=torch.tensor(layout.sites()[:25]+CORE,device=device)
    i=(x+rows[:,0]*pitch)%h
    j=(y+rows[:,1]*pitch)%h
    ts=last+torch.arange(-6,1,device=device)
    batch=torch.arange(n,device=device)[:,None,None,None]
    v=q[batch,ts[...,None],i[:,:,None],j[:,:,None]].reshape(-1,7,41)
    obs=v[:,:,:25]
    target=v[:,-1,25:]-v[:,-2,25:]
    step=(4.5*uniform()-4.).exp()
    t=step*torch.arange(7,device=device)
    noise=torch.randn(obs.shape,device=device,generator=gen)
    level=obs[:,-2:].flatten(1).std(1,keepdim=True)*(uniform()*9.-12.).exp()
    return dataset(obs+level[:,None]*noise,t,layout,target)


def field(k,n,seed,device):
    s=Solver(seed,n,128,device)
    rng=random.Random(seed)
    mode=k%8
    if mode<4:q=s.wave(rng.choice([3,5,7,9,13]),rng.randrange(24,120),rng.randrange(3))
    elif mode<6:q=s.tracer(rng.choice([2,4,6,9]),rng.randrange(18,55),rng.randrange(3))
    else:q=s.active(rng.choice([4,7,10,14,19]),rng.randrange(28,76))
    if not (torch.isfinite(q).all() and q.abs().max()<=100.):raise ValueError(seed)
    return q


@torch.no_grad()
def generate(stage,slot,blocks=16,n=128,repeats=10,device="cuda"):
    """Independent stages and shards. Half of the rows use numerical fields."""
    assert 0<=slot<8 and 0<=stage<10 and 1<=blocks<100
    rows=[]
    root=1550000000+stage*1000000+slot*100000
    for k in range(blocks):
        base=root+100*k
        q=field(k+slot,n,base,device)
        for i,layout in enumerate(LAYOUTS):
            r=sample(q,layout,base+2*i+1,repeats)
            kind=(7*k+3*i+slot*5)%16
            obs,y,step=draw(History(layout),n*repeats,kind,base+2*i+2,device)
            t=step*torch.arange(7,device=device)
            a=dataset(obs[:,:,:25],t,layout,y[:,0])
            rows.append(torch.stack((a,r),1).flatten(0,1))
    src=torch.cat(rows).contiguous()
    assert src.shape==(blocks*6*2*n*repeats,198)
    if not torch.isfinite(src).all():raise ArithmeticError("unstable span source")
    return src
