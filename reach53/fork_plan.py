"""Midpoint versus a longer history on an identical two-frame prefix."""
import numpy as np
import torch
from .geometry import PRIMARY
from .source import INDEX
from .cut_plan import SITES
from .clocks import encode
from .archive import get,stamp

PANELS=("Wave","Scatter","Rolls","Thermal")
UNITS=(100,100,24,35)
LAYOUTS=PRIMARY[::2]
READERS=("RelayPlain","NoProduct")
TICKS=("time","fixed")
LEARNED=("Leverage","Regression","Win","Movement","OnlyClock","Power","NoCross","DirectLoss",
         "EqualWeight","NoMeasure","HardVote","Separate")
FIXED=("Mid","Past","Source","Variation")
NOMINEE=LEARNED[0]
ORDERS=LEARNED+FIXED
RULES=ORDERS+("Uniform",)
LENGTH=68
BUDGET=(28.,8192,.00054)
for a,b in zip(LAYOUTS,PRIMARY[1::2]):
    assert a.step==1 and b.step==2 and a.sites()==b.sites()
    assert a.times()==(-2,-1,0)and b.times()==(-4,-2,0)


def encode_common(x,t,j):
    # Measured x is [N,2,#sites]. All available times are public.
    assert x.shape==(len(t),2,len(SITES))and t.shape[1]==5
    l=LAYOUTS[j]
    idx=[SITES.index(tuple(q))for q in l.xy()]
    obs=x[:,:,idx].reshape(len(x),50)
    before=t[:,:1]+np.arange(-6,0)*np.diff(t[:,:2],axis=1)
    clock=np.column_stack([before,t])
    empty=np.zeros((len(t),75))
    tags=[encode(empty,INDEX[a,0],clock,a,0)[:,75:]for a in PRIMARY[2*j:2*j+2]]
    return np.column_stack([obs,*tags]).astype("f")


def options(v,j):
    assert v.shape[1:]==(2,len(SITES))
    idx=[SITES.index(tuple(q))for q in LAYOUTS[j].xy()]
    return v[:,:,idx].astype("f")


def open_set(src,p,kind):
    name={"public":"Public","options":"Options","targets":"Answer"}[kind]
    path=src/(p+name+".npz")
    with np.load(path,allow_pickle=False)as f:return dict(f)


def public(src,p):
    d=open_set(src,p,"public")
    m=get(src/"manifest.json")[p]
    assert stamp(src/(p+"Public.npz"))==m["public"]
    assert set(d)=={"x","t","unit","record","scale"}
    assert len(d["x"])==m["windows"]and len(set(d["unit"]))==m["units"]
    return d


def purchase(x,value,order):
    # A single option value per row. No candidate bank is accepted here.
    n=len(x)
    assert x.shape==(n,LENGTH)and value.shape==(n,25)and order.shape==(n,)
    first,last=x[:,:25],x[:,25:50]
    tags=torch.where(order[:,None].bool(),x[:,59:68],x[:,50:59])
    f=torch.where(order[:,None].bool(),value,first)
    g=torch.where(order[:,None].bool(),first,value)
    return torch.cat((f,g,last,tags),1)
