"""Bounded-cost history queries. Time labels use native frame offsets."""
import numpy as np
from observatory.h13 import menu as old

PILOT,EXTRA,CENTER,FIRST=old.PILOT,old.EXTRA,old.CENTER,old.FIRST
FIELDS,NAMES=old.FIELDS,old.NAMES
movement=old.movement
SPANS=old.SPANS+((-32,-24,-16,-8,0),)
TIMES=np.r_[SPANS[2][:4],np.arange(9)]
MAXLAG=(4,8,40)
ACTIONS=old.ACTIONS+tuple((i,2,0) for i in range(len(EXTRA)))
OPTIONS=np.stack([old.block(EXTRA[i],SPANS[j],k) for i,j,k in ACTIONS])
PLANS=np.stack([np.vstack([FIRST,row]) for row in OPTIONS])
POLICIES=("Active","Fixed","Physics","Random","Short","Scalar","Farthest","NoSpace","Recent","H13")

def select(x,coords):
    if x.ndim!=5 or x.shape[1:]!=(13,3,20,20):
        raise ValueError("expected archive [N,13,3,20,20]")
    c=np.broadcast_to(coords,(len(x),*coords.shape[-2:]))
    if c.dtype.kind not in "iu" or c.shape[2]!=4:
        raise ValueError("indices")
    t,ch,i,j=c.transpose(2,0,1)
    if (not np.isin(t,TIMES).all() or (ch<0).any() or (ch>2).any() or
            ((t<0)&(ch!=0)).any() or (c[:,:,2:]<0).any() or (c[:,:,2:]>=20).any() or
            ((i>=5)&(i<15)&(j>=5)&(j<15)).any()):
        raise ValueError("unavailable measurement")
    z=x[np.arange(len(x))[:,None],np.searchsorted(TIMES,t),ch,i,j]
    if not np.isfinite(z).all():
        raise ValueError("nonfinite observed measurement")
    return z.astype(float)

def acquire(x,decide):
    p=select(x,FIRST)
    k=np.asarray(decide(p.copy()))
    if k.shape!=(len(p),) or k.dtype.kind not in "iu" or k.min()<0 or k.max()>=len(PLANS):
        raise ValueError("action")
    return np.column_stack((p,select(x,OPTIONS[k]))),k

def normalize(z,ids):
    # The four earlier channels are always scalar. Plan 0 has the same types.
    return old.normalize(z,np.where(ids<len(old.PLANS),ids,0))
