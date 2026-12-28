"""Public measurement factory. Never load a reference, unit or archive ID as a feature."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from . import catalogue as c
from .source import INDEX
from .clocks import encode, offsets
from .geometry import ACTIVE, PAIRS
from .purchase import buy, history

FOLD_SEED=537032
PATTERNS=16


@dataclass(frozen=True)
class Observation:
    data: np.ndarray
    mask: np.ndarray
    lead: int


@lru_cache(maxsize=None)
def pattern(cell):
    layout,lag,cond=c.CELLS[cell]
    assert cond=="missing" and layout.frames==3
    gen=np.random.default_rng(FOLD_SEED+cell)
    # Share one deterministic collection of stochastic masks across methods.
    # This also permits exact refactorization for each nonparametric method.
    return np.argsort(gen.random((PATTERNS,25)),axis=1)[:,:5]


def observe(x,t,cell,panel):
    layout,lag,condition=c.CELLS[cell]
    n=len(x)
    dt,_=offsets(t,layout,lag)
    seed=FOLD_SEED+1000*(1+c.CODES[panel])+cell
    q,_=buy(x[:,:,c.indices(layout)],layout,lag,dt,
            condition="clean" if condition=="missing"else condition,seed=seed)
    if condition=="missing":
        i=np.random.default_rng(seed).integers(PATTERNS,size=n)
        dropped=pattern(cell)[i]
        m=q.available.reshape(n,3,25)
        np.put_along_axis(m,dropped[:,None],False,axis=2)
        q.values[~q.available]=0.
        assert (q.available.sum(1)==60).all()
    data=encode(q.values,INDEX[layout,0],t,layout,lag)
    return Observation(data,q.available,lag)


def decision_input(x,t,layout):
    assert layout in ACTIVE
    idx=c.indices(layout)[:23]
    dt,factor=offsets(t,layout,0)
    v=x[:,np.asarray(layout.times())+10][:,:,idx].reshape(-1,69).copy()
    code=np.full(len(v),ACTIVE.index(layout))
    # Common metadata for a policy is the mean native dt, step and layout.
    # The reader also receives fractional durations for nonuniform archives.
    return np.column_stack([v,code,dt]).astype("f")


def ordered_packet(x,t,layout,action):
    # Called by the experiment runner after actions have been chosen.
    assert layout in ACTIVE
    n=len(x)
    a=np.asarray(action)
    if a.shape!=(n,)or a.dtype.kind not in "iu"or (a<0).any()or (a>=45).any():
        raise ValueError("invalid paid pair")
    dt,_=offsets(t,layout,0)
    q,ids=buy(x[:,:,c.indices(layout)],layout,0,dt,lambda *_:a)
    codes=np.asarray([INDEX[layout,j]for j in range(len(PAIRS))])[ids]
    return Observation(encode(q.values,codes,t,layout,0),q.available,0)


def machine_batches(x,t,panel,indices=range(len(c.CELLS)),limit=72000):
    group=[]
    count=0
    for j in indices:
        q=observe(x,t,j,panel)
        group.append((j,q))
        count+=len(q.mask)
        if count>=limit:
            yield stack(group)
            count,group=0,[]
    if group:yield stack(group)


def stack(group):
    ids=np.asarray([j for j,_ in group])
    data=np.concatenate([q.data for _,q in group])
    mask=np.concatenate([q.mask for _,q in group])
    lead=np.repeat(np.asarray([q.lead for _,q in group],dtype="i8"),len(group[0][1].data))
    assert data.shape==(len(lead),84)and mask.shape==(len(lead),75)
    return ids,data,mask,lead
