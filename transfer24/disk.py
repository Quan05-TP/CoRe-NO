"""Read-only simulation pages used across sequential local fits."""
from pathlib import Path
import numpy as np
from . import shifts as S, particles as T


def materialize(path,target=None):
    layout = [(k,int(i),4)for k in ("plate",)for i in S.S.index("fit",k)]
    if target is not None:
        layout += [("fine",int(i),4)for i in T.fine_ids("fit",target)]
    where = path/("coarse.npy" if target is None else f"mixed{target}.npy")
    shape = (sum(v for _,_,v in layout),100,20,20)
    if where.exists():
        data = np.load(where,allow_pickle=False,mmap_mode="r")
        if data.shape!=shape or data.dtype!="<f4":
            raise ValueError(where)
        return data
    partial = where.with_suffix(".part.npy")
    d = np.lib.format.open_memmap(partial,"w+",shape=shape,dtype="<f4")
    for j,(k,i,_) in enumerate(layout):
        with np.load(path/k/f"draw{i:05d}.npz",allow_pickle=False)as a:
            expect = T.V.BASE+7351*i if k=="fine" else 87536489+1367*i
            if int(a["seed"])!=expect:
                raise ValueError((i,k))
            d[j*4:j*4+4] = a["trajectory"]
    d.flush()
    del d
    partial.replace(where)
    return np.load(where,allow_pickle=False,mmap_mode="r")
