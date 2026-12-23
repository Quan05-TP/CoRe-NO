"""Matched, adjacent forecast origins. Both views stay in one split.

The neighbor is for training only. Each model processes one origin at a
time in train and test. No normalization is shared across examples.
"""
import torch
from ..h17 import cavity

LAGS=(24,16,8,4,3,2,1,0,-1,-2)
REQUIRED=tuple(sorted(set(LAGS)|{v-1 for v in LAGS},reverse=True))

def pair(frames):
    a,b=[cavity.summarize({k:frames[k-offset]for k in LAGS})for offset in (0,1)]
    d={k:torch.stack([a[k],b[k]],1).flatten(0,1)for k in a}
    verify(d)
    return d

def verify(d):
    h=d["hidden"]
    if len(h)%2 or h.shape[1:]!=(5,10,10):raise ValueError("shape")
    if not torch.equal(h[::2,2:],h[1::2,1:4]):raise ValueError("interior offsets")
    for k in cavity.PLANS:
        a=d[k]
        if not torch.equal(a[::2,:8],a[1::2,8:16]):raise ValueError("station alignment")
    if not torch.equal(h[:,-1,3:7,3:7].flatten(1),d["y"]):raise ValueError("origin")
