"""Verify paired aggregation and diagnostics against an independent CPU route."""
from pathlib import Path
import numpy as np
import torch
from . import manifest73 as d, score73 as s
from reach53.budget import configure


def exercise(device):
    configure()
    torch.manual_seed(730891)
    rng=np.random.default_rng(73110)
    n,m=7,12
    N=n*m
    y=torch.randn((N,16),dtype=torch.double,device=device)
    f=torch.randn((N,6,len(s.READERS),16),dtype=torch.double,device=device)
    f[:,:,s.READERS.index("OldZero")]=0.
    a=torch.as_tensor(rng.integers(0,6,(N,len(s.ACTIONS))),device=device)
    a[:,s.FIXED]=torch.arange(6,device=device)
    a[:,0]=torch.arange(N,device=device)%6
    a[:m,0]=1
    a[m:m*2,0]=3
    info=torch.rand((N,6,d.c.AUDIT),device=device,dtype=torch.double)
    state=torch.rand((N,6,d.c.FORECAST),device=device,dtype=torch.double)
    values,e=s.reduce(f,y,a,m)
    items=s.describe({},f,y,a,e,info,state)
    cpu=s.independent.direct(lambda i:f[:,i].cpu().numpy(),y.cpu().numpy(),a.cpu().numpy(),
                       np.arange(0,N,m),m,s.READERS,s.ACTIONS)
    raw={k:v.cpu().numpy()for k,v in values.items()}
    v=s.verify(raw,cpu)
    assert v["absolute_ok"] and v["relative"]<1.e-12
    assert v["points"]==len(s.READERS)*len(s.ACTIONS)+len(s.ACTIONS)+len(s.d.EXTRA)
    assert abs(items[0]["center"]-cpu["grid"][:,0,0,0].sum()/cpu["target"][:,0].sum())<1.e-12
    assert len(items[1])==25
    print("verified",v,flush=True)
    raw["grid"][1,0,3,0]+=.1
    assert not s.verify(raw,cpu)["absolute_ok"]
    print("score perturbation detected",flush=True)


if __name__=="__main__":exercise("cpu")
