"""Two adjacent retrospective views, with independent normalizers."""
from . import geometry
import torch
LAGS=(*geometry.LAGS,-1,-2)
REQUIRED=tuple(sorted(set(LAGS)|{t-1 for t in LAGS},reverse=True))

def pair(frames):
    a,b=[geometry.gather({t:frames[t-j]for t in LAGS})for j in (0,1)]
    d={k:torch.stack([a[k],b[k]],1).flatten(0,1)for k in a}
    h=d["hidden"]
    if h.shape!=(len(d["y"]),5,10,10):raise ValueError("shape")
    if not torch.equal(h[::2,2:],h[1::2,1:4]):raise ValueError("hidden timing")
    if not torch.equal(h[:,-1,3:7,3:7].flatten(1),d["y"]):raise ValueError("target")
    for k in geometry.PLANS:
        if not torch.equal(d[k][::2,:8],d[k][1::2,8:16]):raise ValueError("pilot")
    return d
