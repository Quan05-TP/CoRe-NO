"""Development splits. The external reserve has no path in this module."""
from pathlib import Path
import json,numpy as np
from .intake import sites,CORE,tag


def save(root,out,work):
    from .screen import bank
    u=bank(root,work)
    for n,v in zip((128,128,840,1280),u):
        if v.shape!=(n,829):
            raise ValueError("development")
    folder=out/"explore"
    f=folder/"history.npz"
    v=np.vstack(u).astype("<f4")
    if f.exists():
        assert np.array_equal(np.load(f,allow_pickle=False)["v"],v)
    else:
        np.savez_compressed(f,v=v)
    print("historical",v.shape,f.stat().st_size,tag(v),flush=True)
