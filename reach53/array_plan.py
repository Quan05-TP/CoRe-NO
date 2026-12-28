"""An acquisition plan chooses 27 exterior measurements after seeing 48.

Every admissible option costs exactly 75 and has the same exclusion zone.
The base option reproduces the 25-station, three-time layout exactly.
The historical options use time coordinates already fixed at query time.
"""
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
import torch
from .geometry import Layout,CORE,rot
from .source import draw

GAPS=(4,8,14)
CONTEXT=(-2,-1,0)
SLOW=(-6,-4,-3)
NAMES=("Back","Normal","Wide","Tangent","Spread","Corner",
       "Past","DeepPast","Mixed","Long",
       "West","South","East","North")
K=len(NAMES)
FIXED=tuple(Layout(gap=g)for g in GAPS)
assert K==14


def rays(a,v):
    return [rot((a,b),t)for t in range(4)for b in v]


def stations(g):
    return rays(-g-2,(-2,-1,0,1))


def landmarks(g):
    # Extra station for the baseline. Reproduce the full earlier order
    # only when comparing models using that original data interface.
    return Layout(gap=g).sites()[24]


def options(g):
    a=-g-2
    w=-(g+1)
    front=stations(g)
    back=rays(-18,(-1,0))
    ring=rays(a-1,(-1,0))
    wing=rays(a,(-4,3))
    wide=rays(a,(w,-1-w))
    elbow=[rot((a,a+j),t)for t in range(4)for j in (0,2)]
    key=landmarks(g)
    def trace(x,times=CONTEXT):
        return [(i,j,t)for t in times for i,j in x]
    common=trace(front)
    history=rays(a,(-1,0))+[(a,-2)]
    extra=[trace(s+[key])for s in (back,ring,rays(a-3,(-1,0)),wing,wide,elbow)]
    extra+=[trace(history,SLOW),trace(ring+[key],SLOW),
            trace(wing+[key],(-6,-2,0)),trace(back+[key],(-6,-3,0))]
    for d in range(4):
        arc=[rot((a-1,x),d)for x in range(-3,3)]+[rot((a-3,x),d)for x in (-2,-1,0)]
        extra.append(trace(arc))
    assert len(extra)==K
    for x in extra:
        assert len(set(common+x))==75 and len(x)==27
        assert all(max(abs(i+.5),abs(j+.5))>=g+1.5 and max(abs(i+.5),abs(j+.5))<=18.5
                   for i,j,t in common+x)
    first=Layout(gap=g)
    assert set(common+extra[0])==set(trace(list(first.sites()[:25])))
    return common,extra


@lru_cache(maxsize=1)
def mesh():
    maps=[]
    points=[]
    for g in GAPS:
        c,s=options(g)
        ordered=sorted(set((i,j) for i,j,t in c+sum(s,[])))
        loc={p:i for i,p in enumerate(ordered)}
        def ids(z):
            return [(t+6,loc[i,j])for i,j,t in z]
        maps.append(np.array([ids(c+r)for r in s]))
        points.append(ordered)
    return points,np.stack(maps)


def table(g):
    return np.array([c+r for c,s in [options(g)]for r in s],int)


def sample(z,g):
    # z [N,7,sites] with one value per physical position and time,
    # including a shared realization of noise wherever a reading recurs.
    m=torch.as_tensor(mesh()[1][GAPS.index(g)],device=z.device)
    x=z[:,m[...,0],m[...,1]]
    return x[:,0,:48],x[:,:,48:]


@dataclass(frozen=True)
class Padded:
    gap:int

    def sites(self):
        a=mesh()[0][GAPS.index(self.gap)]
        return a+[a[-1]]*((-len(a))%33)

    @property
    def frames(self):
        # source.draw internally stores groups of 33 stations. The grid
        # carries the actual seven time stamps, independent of grouping.
        return len(self.sites())*7//33

    def times(self):
        return tuple(range(-6,1))


def concatenate(xt,target,dt,g,seed,noise=True):
    gen=torch.Generator(device=xt.device).manual_seed(seed)
    if noise:
        common,_=sample(xt,g)
        std=common.std(1,keepdim=True)
        scale=(torch.rand((len(xt),1),generator=gen,device=xt.device)*9.-12.).exp()*std
        xt=xt+torch.randn(xt.shape,device=xt.device,generator=gen)*scale[:,None]
    x,z=sample(xt,g)
    return torch.cat((x,torch.full_like(dt,GAPS.index(g)),dt,z.flatten(1),target),1)


def analytic(g,seed,n,kind,device):
    obj=Padded(g)
    z,y,dt=draw(obj,n,kind,seed,device,noise=False)
    return concatenate(z.reshape(n,7,-1),y[:,0],dt,g,seed+19)


def numerical(u,g,seed,repeats):
    n,t,h,w=u.shape
    device=u.device
    gen=torch.Generator(device=device).manual_seed(seed)
    def idx(k):
        return torch.randint(k,(n,repeats,1),generator=gen,device=device)
    assert h==w and h>=128 and t>=7
    p=1+idx(3)
    xy=torch.tensor(mesh()[0][GAPS.index(g)]+list(CORE),device=device)
    i=(idx(h)+p*xy[:,0])%h
    j=(idx(w)+p*xy[:,1])%w
    times=idx(t-6)+torch.arange(7,device=device)
    who=torch.arange(n,device=device)[:,None,None,None]
    z=u[who,times[...,None],i[:,:,None],j[:,:,None]].reshape(n*repeats,7,-1)
    y=z[:,-1,-16:]-z[:,-2,-16:]
    dt=(torch.rand((len(y),1),generator=gen,device=device)*4.6-4.).exp()
    return concatenate(z[:,:,:-16],y,dt,g,seed+111)


def public(pool):
    assert pool.shape[1]==66+27*K
    return pool[:,:50]


def purchase(x,action,values):
    assert x.shape[1]==50 and values.shape==(len(x),27) and action.shape==(len(x),)
    return torch.cat([x[:,:48],values,x[:,48:],action[:,None].float()],1)


def pay(pool,order):
    z=pool[:,50:-16].reshape(len(pool),K,27)
    v=z.gather(1,order[:,None,None].expand(-1,1,27)).squeeze(1)
    return purchase(public(pool),order,v)


def observe(pool,seed):
    a=torch.randint(K,(len(pool),),generator=torch.Generator(device=pool.device).manual_seed(seed),
                    device=pool.device)
    return torch.cat((pay(pool,a),pool[:,-16:]),1)


def older(folder):
    # Unblinded 60-trajectory H52 screen with identical centers for every action.
    from .dev import KEYS
    for key in KEYS:
        data=sorted(folder.glob(key+"*.npz"))
        assert len(data)==20
        a=np.stack([np.load(b,allow_pickle=False)["x"]for b in data])
        n,_,h,w=a.shape
        dt=2./101. if h==256 else 84./55.
        for p in ((1,3,6)if h==256 else (1,3)):
            axis=lambda h:(h//4,3*h//4)if 19*p<=h//4 else(h//2,)
            for g in GAPS:
                xy=p*np.asarray(mesh()[0][GAPS.index(g)]+list(CORE))
                z=np.concatenate([a[:,:,i+xy[:,0],j+xy[:,1]] for i in axis(h)for j in axis(w)])
                z=torch.tensor(z,dtype=torch.float32)
                target=z[:,-1,-16:]-z[:,-2,-16:]
                yield key,p,g,concatenate(z[:,:,:-16],target,torch.full((len(z),1),dt),g,0,False)
