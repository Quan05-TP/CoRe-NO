"""Swap the two complete historical snapshots within the same input."""
import torch
import numpy as np
from design43 import aperture as A


def indices():
    _,p,_,_=A.layout()
    rows={tuple(t):j for j,t in enumerate(p)}
    idx=np.arange(371)
    for j,(u,v,t)in enumerate(p):
        if t in (-3,-2):idx[j]=rows[u,v,-5-t]
    assert (idx!=np.arange(371)).sum()==32
    assert np.array_equal(idx[idx],np.arange(371))
    return idx


def change(x):
    v=x[:,indices()]
    np.testing.assert_array_equal(np.sort(x[:,:67],axis=1),np.sort(v[:,:67],axis=1))
    np.testing.assert_array_equal(x[:,67:],v[:,67:])
    return v


def roughness(x):
    # A purely exterior anti-calibration statistic. No claim that
    # order changes should make all interior targets unpredictable.
    _,p,_,_=A.layout()
    ix={tuple(v):j for j,v in enumerate(p)}
    table=[[ix[u,v,t]for u,v,s in p if s==-3]for t in (-3,-2,-1)]
    a,b,c=(x[:,k].astype(float) for k in table)
    return np.linalg.norm(a-2.*b+c,axis=-1)/(np.linalg.norm(a-b,axis=-1)+
                     np.linalg.norm(b-c,axis=-1)+1.e-20)


@torch.no_grad()
def check(base):
    from design43 import diversity as E
    from .stress import surrogate
    torch.set_num_threads(1)
    x,_=E.sample(base,"cuda")
    for label,t in (("real",x),("swap",change(x)),("units",surrogate(x,445501)),
                    ("raw",surrogate(x,445531,False))):
        r=roughness(t)
        print(label,np.mean(r.reshape(13,576),1).round(4),flush=True)
