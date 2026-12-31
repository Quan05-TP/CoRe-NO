"""Historical competitors and dense probes on a shared sensor interface.

Torch tensors for GPU or CPU and NumPy arrays for the historical Trace
library. Reuse of the computed Trace kernel answers across replicated
seeds is exact. No estimate consumes next-query values or a dataset code.
"""
from pathlib import Path
import torch,numpy as np,time
from . import compare79 as c,compare74 as lib,layout74 as l
from . import memory80 as m,adapt74 as old
from .registry import ar,table,save
from .design80 import rms,ctr

BASIC=lib.LINEAR
PATCH=tuple("Ref_"+s for s in m.NAMES)
CLASSIC=tuple("Legacy_"+s for s in c.READERS)
PLUS=tuple("All_"+s+tag for s in BASIC if s not in m.CONTROL
           for tag in m.EXT)
NAMES=CLASSIC+PATCH+PLUS


def history(h,q,g):
    a,b=l.gather(h,g)
    return torch.cat((a[:,:,0],q),1)


def linear(h,q,g,batch=24):
    x=history(h,q,g)
    out=[]
    for t in x.split(batch):
        raw=lib.baseline(t.detach().cpu().numpy(),g,0)
        assert np.isfinite(raw).all()
        out.append(torch.as_tensor(raw,device=q.device))
    return torch.cat(out)


def patch(h,q,g,base,legacy):
    anchor=base[0][0][0]
    ref=legacy[:,:,[BASIC.index(k)for k in m.CONTROL[2:]]]
    packets=history(h,q,g)
    # Include AKR and H53 from the frozen original implementation, plus
    # the linear library results on all historical copies of Dense.
    pred=torch.cat((old.h53(anchor,packets,g,0)[:,:,None],
                    old.akr(packets,g,0)[:,:,None],ref.double()),2)
    first=m.calibrate(h,q,g,pred[:,:20],pred[:,20:])
    idx=[j for j,k in enumerate(BASIC)if k not in m.CONTROL]
    z=legacy[:,:,idx].double()
    rest=m.calibrate(h,q,g,z[:,:20],z[:,20:])
    rest=rest.unflatten(-2,(len(idx),len(m.EXT)+1))[:,:,:,1:].flatten(2,3)
    return torch.cat((first,rest),2)


def read(h,q,g,model,legacy):
    assert legacy.shape==(len(h),20+q.size(1),len(BASIC),16)
    main=c.read(g,0,h,q,model,legacy[:,20:])[0]
    other=patch(h,q,g,model,legacy)
    u=torch.cat((main,other),2)
    assert u.shape==(*q.shape[:2],len(NAMES),16)and u.isfinite().all()
    return u


def raw(h,q,g,model,legacy,batch=16):
    return torch.cat([read(a,b,g,model,w) for a,b,w in
                  zip(h.split(batch),q.split(batch),legacy.split(batch))])


def check(h,q,g,model,legacy):
    a=read(h,q,g,model,legacy)
    b=m.predict(h,q,g,model[0][0][0])
    assert torch.equal(legacy[:,20:],a[:,:,[CLASSIC.index("Legacy_"+k)
           for k in BASIC]].to(legacy))
    torch.testing.assert_close(b,a[:,:,len(CLASSIC):len(CLASSIC)+len(PATCH)],
                               atol=1.e-8,rtol=2.e-5)
    q2=q.clone()
    q2[:,1:]=q2[:,1:]*-1.7+torch.arange(q2.size(-1),device=q.device)*.001
    d=read(h,q2,g,model,linear(h,q2,g))
    torch.testing.assert_close(a[:,0],d[:,0],atol=1.e-7,rtol=1.e-5)
    return float((a[:,0]-d[:,0]).abs().max())
