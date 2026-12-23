"""Two adaptive choices with no index reachable twice."""
import numpy as np
from . import stream as S

LEFT,RIGHT=S.IDS.values()
SHARED=np.intersect1d(LEFT,RIGHT)
# Pair a long-memory or transverse observation with a recent normal trace.
def table():
    # Row groups: 4 recent cross-sections at both current and previous times,
    # two sides of the gap at -4, then even earlier arc observations.
    a1=[20,21,22,23,28,29,30,31,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,51]
    b1=list(range(75,91))+list(range(91,107,2))
    a2=np.setdiff1d(LEFT,np.r_[SHARED,a1])
    b2=np.setdiff1d(RIGHT,np.r_[SHARED,b1])
    return np.array([a1,b1]),np.array([a2,b2])
FIRST,SECOND=table()

def menu(c,group):
    m=np.array(group)
    masks=[np.zeros(len(m),bool),np.ones(len(m),bool)]
    for flag in (m==0,m==1,m<2):
        masks.extend([flag,~flag])
    return np.where(np.array(masks),c[1],c[0])

A=menu(FIRST,[0]*8+[1]*6+[2]*8+[3]*2)
B=menu(SECOND,[0]*6+[1]*8+[2]*8+[3]*3)
K=len(A)

def patterns():
    return np.array([np.r_[SHARED,a,b]for a in A for b in B])

def masks():
    from .actions import as_mask
    return as_mask(patterns())

def read(s,history,index):
    """history is initialized with NaNs and modified only by Stream.step."""
    index=np.broadcast_to(index,(s.batch,index.shape[-1]))
    for q in index.T:
        history[s.row,q]=s.step(q)
    return history

def deploy(x,policy):
    s=S.Stream(x)
    vals=np.full(x.shape,np.nan,dtype=x.dtype)
    read(s,vals,SHARED)
    a,stats=policy.first(vals.copy())
    if np.any((a<0)|(a>=K)):raise ValueError("first action")
    read(s,vals,A[a])
    b,extra=policy.second(vals.copy(),a)
    if np.any((b<0)|(b>=K)):raise ValueError("second action")
    read(s,vals,B[b])
    ids=s.receipt()
    if not np.array_equal(ids,patterns()[a*K+b]):raise ValueError("receipt")
    return dict(order=ids,arm=a*K+b,**stats,**extra)

def check():
    arr=patterns()
    if not np.array_equal(SHARED[:S.PILOT],np.arange(S.PILOT)):raise ValueError("pilot")
    if not len(SHARED)==26 or A.shape!=(K,24)or B.shape!=(K,25):raise ValueError("shape")
    if not len(np.unique(arr,axis=0))==K*K or not len(np.unique(masks(),axis=0))==K*K:
        raise ValueError("duplicate")
    if not np.array_equal(np.sort(arr[0]),np.sort(LEFT)):raise ValueError("left")
    if not np.array_equal(np.sort(arr[K+1]),np.sort(RIGHT)):raise ValueError("right")
    if not np.array_equal(np.unique(arr),np.arange(S.N)):raise ValueError("domain")
check()
