"""External counterfactual design with an unchanged 27+48 current budget.

The nine pilot histories, original Dense and two additional readout
geometries are shared by every method. No interior sensors at any time.
"""
from functools import lru_cache
import torch,numpy as np
from reach53.aperture import design,CORE
from .grid68 import TARGET,GAPS

LAYOUTS=("Dense","Along0","Along1")
OLD=2
S=4
# Four independent address sets. Disjointness is checked below. Physical
# correlation remains possible, so they are not statistical replicates.
SHIFTS=((-40,-40),(-40,40),(40,-40),(40,40))
END=(3,8,13,18,23)
N=len(SHIFTS)*len(END)
BUDGET={14:5840,4:4464}


@lru_cache(None)
def array(g):
    assert g in GAPS
    old=design(g)[OLD].copy()
    alt=[]
    for j in range(2):
        more=[]
        for u in range(-2,2):
            for r in (g+3,g+5,g+6):
                for v in (-r,r-1):
                    x,y=(u,v)if j==0 else (v,u)
                    more.extend(((x,y,-1),(x,y,0)))
        alt.append(np.vstack((old[:27],more)))
    grid=np.stack((old,*alt))
    assert grid.shape==(3,75,3)
    assert all(len(set(map(tuple,x)))==75 for x in grid)
    assert (grid[:,:27]==old[:27]).all()
    assert np.max(abs(grid[...,:2]+.5),-1).min()>=g+1.5
    assert grid[...,2].min()==-2 and grid[...,2].max()==0
    assert np.max(abs(grid[...,:2]+.5))<21
    return grid


@lru_cache(None)
def past(g):
    a=array(g)
    # One common exterior history. Count physical addresses once, even
    # when referenced by multiple proxy tasks or policies.
    offsets=np.array([(*xy,t)for xy in SHIFTS for t in END])
    loc=np.vstack((a.reshape(-1,3),TARGET))[None]+offsets[:,None]
    uq,ids=np.unique(loc.reshape(-1,3),axis=0,return_inverse=True)
    ids=ids.reshape(loc.shape[:2])
    assert np.array_equal(uq[ids],loc)
    high=np.max(abs(uq[:,:2]+.5),-1)
    assert high.min()>=g+1.5 and high.max()<64
    assert uq[:,2].min()>=0 and uq[:,2].max()<26
    assert len(uq)<=BUDGET[g]
    ix=ids[:,:225].reshape(N,3,75)
    iy=ids[:,225:].reshape(N,2,16)
    assert len(uq)==sum(len(set(group.flat))for group in np.array_split(ids,4))
    assert set(ix.flat).isdisjoint(iy.flat)
    return uq,ix,iy


def gather(history,g):
    addr,ix,iy=past(g)
    assert history.ndim==2 and history.size(1)==len(addr)
    tensor=lambda a:torch.as_tensor(a,device=history.device)
    pair=history[:,tensor(iy)].double()
    return history[:,tensor(ix)],pair[:,:,1]-pair[:,:,0]


def read(z,g,start=28):
    # z is a batch of [time,128,128] recordings, center at (64,64).
    assert z.ndim==4 and tuple(z.shape[2:])==(128,128)and z.dtype==torch.float32
    assert 28<=start<z.size(1)
    t=np.arange(start,z.size(1),8)
    offsets=np.stack((t*0,t*0,t),-1)
    def get(addr):
        i,j,k=torch.as_tensor(addr,device=z.device).unbind(-1)
        return z[:,k,i+64,j+64]
    h=get(past(g)[0])
    v=get(array(g)[None]+offsets[:,None,None])
    y=get(TARGET[None]+offsets[:,None]).double()
    assert all(torch.isfinite(w).all()for w in (h,v,y))
    return dict(history=h,pilot=v[:,:,0,:27],extra=v[:,:,:,27:],answer=y[:,:,16:]-y[:,:,:16])
