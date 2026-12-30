"""Which signed response contrasts have identifiable cross-covariance?"""
from functools import lru_cache
import numpy as np
from .grid68 import TARGET,layout,NAMES,GAPS,source_book,SHIFTS


def canonical(a):
    z=np.asarray(a,np.int64)
    flat=z.reshape(-1,3)
    j=(flat!=0).argmax(1)
    sign=np.where(flat[np.arange(len(flat)),j]<0,-1,1)
    return (sign[:,None]*flat).reshape(z.shape)


def lags(sites):
    # Only pairwise differences, with the sign quotient appropriate to
    # the covariance of a single real scalar process.
    seen=set()
    for first in range(0,len(sites),96):
        z=canonical(sites[first:first+96,None]-sites[None])
        key=(z[...,0]*1024+z[...,1])*1024+z[...,2]
        seen.update(np.unique(key).tolist())
    return seen


def code(a):
    z=canonical(a)
    return (z[...,0]*1024+z[...,1])*1024+z[...,2]


def response(plan,seen):
    blind=set(code(plan[:,None]-plan[None]).flat)-seen
    if blind:raise ValueError("missing input autocovariance lag")
    # Work in the centered observation and centered spatial response spaces.
    # The common scalar offset is removed from the entire purchase.
    delta=code(TARGET[:,None]-plan[None])
    unknown=sorted(set(delta.flat)-seen)
    m=len(plan)
    p=np.eye(16)-1./16
    q=np.hstack((-p,p))
    cols=[]
    for h in unknown:
        mat=q@(delta==h)
        cols.append(mat-mat.mean(1,keepdims=True))
    if not cols:return dict(unknown=0,rank=0,recoverable=15)
    h=np.concatenate(cols,1)
    rank=int(np.linalg.matrix_rank(h@h.T,tol=1.e-8))
    return dict(unknown=len(cols),rank=rank,recoverable=15-rank)


def groups(g):
    p="Dispersive"
    union,x,y=source_book(p,g)
    z=layout(p,g)
    offsets=np.array([(r,0,0)for r in SHIFTS])
    for i,row in enumerate(z):
        yield NAMES[i],"Packet",row,lags(row)
        history=(row[None]+offsets[:,None]).reshape(-1,3)
        yield NAMES[i],"Translated",row,lags(history)
    for kind,positions in (("Bank",union[np.unique(x)]),("BankPlusResponses",union)):
        # Query lags belong to the interval [-4,4]. All shifts repeat every
        # five frames. Two windows realize every possible temporal alias.
        subset=positions[positions[:,2]<10]
        available=lags(subset)
        for i,row in enumerate(z):yield NAMES[i],kind,row,available


def audit():
    for g in GAPS:
        for name,stage,plan,known in groups(g):
            result=response(plan,known)
            if stage=="BankPlusResponses":assert result["unknown"]==0
            yield dict(gap=g,layout=name,access=stage,**result)


if __name__=="__main__":
    for row in audit():print(*row.values())
