"""Smoke tests on reduced numerical priors. Do not import a target panel."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from . import geometry,matrix as B,local,pulse,plates,stock
from ..h15 import kernels,fit
from ..h17 import bounded


def plates_check(root,bs=12):
    # Probe minimum and maximum reporting step on every grid.
    from collections import defaultdict
    selected=defaultdict(list)
    for j in range(8):
        for i in range(48):
            if not plates.stationary(j,i):continue
            n,z,r,_,span=pulse.cadence(j,i,False,True)
            selected[n,z].append((span[0],j,i))
    cases=[]
    for pairs in selected.values():
        assert len(pairs)==24
        cases.extend((j,i)for _,j,i in (min(pairs),max(pairs)))
    assert len(set(cases))==8
    for j in sorted(set(k for k,i in cases)):
        pulse.simulate(root,j,count=48,bs=bs,key="rolls",regular=True,selected=lambda a,b:(a,b)in cases)
    for j,i in cases:
        with np.load(root/"rolls"/f"s{j:02d}.{i:04d}.npz")as d:
            stock.check(d,"rolls",j,i)
            h=d["hidden"]
            assert all(np.isfinite(d[k]).all()for k in (*geometry.PLANS,"hidden","params","y"))
            assert h.shape==(2*bs,5,10,10)and np.array_equal(h[::2,2:],h[1::2,1:4])
            assert np.array_equal(h[:,-1,3:7,3:7].reshape(2*bs,-1),d["y"])
            assert d["params"].shape==(2*bs,3)
            print("GRID",j,i,int(d["nx"]),int(d["n"]),round(float(d["wall"]),9),float(np.std(d["y"])),flush=True)


@torch.no_grad()
def controls(root):
    fit.seedall(433907)
    for name in geometry.PLANS:
        d=local.mini(root,name)
        x,_=kernels.pooled(d["design"],B.QUERY_N)
        assert len(x)==B.QUERY_N
        outputs=set()
        for k in B.ANALYTIC:
            fit.elapsed(0.)
            t=time.monotonic()
            z=({k:bounded.predict(name,d["fit"],d["dev"],x)}if k=="BoundedAKR"else kernels.predict(name,d,x,[k]))
            assert not outputs.intersection(z)
            outputs.update(z)
            for key,p in z.items():
                assert torch.isfinite(p).all()and p.shape==(len(x),16)
                if key=="Hold":assert not p.count_nonzero()
            print("CONTROL",name,k,len(z),round(fit.elapsed(t),3),flush=True)
        assert outputs==set(B.CLOSED)
        del d


if __name__=="__main__":
    torch.set_num_threads(1)
    if "plates"in sys.argv[2:]:plates_check(Path(sys.argv[1])/"preflight")
    if "controls"in sys.argv[2:]:
        with torch.cuda.stream(torch.cuda.Stream()):controls(Path(sys.argv[1]))
