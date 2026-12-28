"""Previously unblinded isothermal layer runs, development only."""
import numpy as np
from .geometry import TEST, PRIMARY, CROSS, CORE
from .source import INDEX
from .archive import sha,get


def thermal(folder):
    import torch
    old=sorted(set(end*20-k*h for end in (10,15,20)for k in range(5)for h in (1,5,20))
               |{0,5,20,100})
    a=[]
    for i in range(24):
        f=folder/f"case{i}_96.npy"
        w=np.load(f,allow_pickle=False)
        assert w.shape==(len(old),96,49)
        assert get(f.with_suffix(".json"))["hash"]==sha(w.tobytes())
        a.append(w)
    a=np.stack(a)
    terms=[]
    # Use the same terminal time for all layouts and two historical z cuts.
    for h in (1,5,20):
        b=a[:,[[old.index(end*20-j*h)for j in range(4,-1,-1)]for end in (10,15,20)]]
        for layout in (CROSS,)+PRIMARY:
            coords=np.asarray(layout.sites()[:25]+CORE)
            centers=((x,z)for x in (12,36,60,84)for z in (20,28))
            grid=coords[None]+np.asarray(list(centers))[:,None]
            assert grid[...,1].min()>=0 and grid[...,1].max()<=48
            sample=b[:,:,:,grid[...,0]%96,grid[...,1]].transpose(0,1,3,2,4)
            x=sample[...,4+np.asarray(layout.times()),:25].reshape(-1,75)
            y=(sample[...,4,25:]-sample[...,3,25:]).reshape(-1,16)
            packet=np.column_stack([x,np.full(len(x),INDEX[layout,0]),np.full(len(x),.05*h)])
            terms.append((torch.tensor(packet,dtype=torch.float32),y,h,layout))
    return terms
