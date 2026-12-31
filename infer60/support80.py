"""Inspect the complete historical support on the A800 training archive.

Decouple preparation of training data from all public test archives.
Check actual historical addresses, invariant prior codes, and validate
the input interface for three layouts, including the weak-history case.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure,clock
from . import layout74 as layout,source74 as sim,cov79 as cv,adapt74 as base
from .registry import ar,table

def sites(g):
    xy,ix,iy=layout.past(g)
    endpoints=layout.array(g)
    pilots=xy[ix].reshape(4,5,3,75,3)
    offset=np.array([[(*s,t)for t in layout.END]for s in layout.SHIFTS])
    assert np.all(pilots-offset[:,:,None,None]==endpoints)
    assert np.all(xy[iy].reshape(4,5,32,3)-offset[:,:,None]==layout.TARGET)
    assert len(xy)==4060 and len(np.unique(xy,axis=0))==4060
    assert set(ix.flat)|set(iy.flat)==set(range(4060))
    return xy,ix,iy

@torch.no_grad()
def run(root,i,home):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    bench=clock("cuda")
    data=[]
    for g in layout.GAPS:
        addresses,ix,iy=sites(g)
        start=clock("cuda")
        bank=cv.bank(g,torch.device("cuda:0"))
        print("cache",i,g,clock("cuda")-start,flush=True)
        for role in sim.ROLES:
            for k,name in enumerate(sim.KINDS):
                start=clock("cuda")
                src=sim.file(home,i,role,g,k)
                h,q,y=sim.fetch(home,i,role,g,k)
                srcsha=ar.stamp(src)
                assert h.shape==(sim.SIZE,4060) and y.shape==(sim.SIZE,16)
                assert (q[:,:,:27]==q[:,:1,:27]).all()
                x,z=layout.gather(h,g)
                assert x.shape==(sim.SIZE,20,3,75) and z.shape==(sim.SIZE,20,16)
                assert torch.isfinite(h).all() and torch.isfinite(q).all()
                io=clock("cuda")-start
                start=clock("cuda")
                hist=torch.cat([bank.support(a) for a in h.split(128)])
                assert hist.shape==(sim.SIZE,4,cv.K) and hist.isfinite().all()
                total=[]
                for j in range(3):
                    now=q[:,j:j+1]
                    p=bank.predict(j,now,hist.mean(1,True))
                    ak=base.akr(now,g,j)
                    assert p.isfinite().all()and ak.isfinite().all()
                    tgt=y-y.mean(1,True)
                    u=torch.cat((p[:,0],ak),1)
                    err=(u-u.mean(-1,True)-tgt[:,None]).square().mean(-1).sqrt().sum(0)
                    ref=tgt.square().mean(-1).sqrt().sum().clamp_min(1.e-25)
                    total.extend((err/ref).cpu().tolist())
                data.append(dict(slot=i,role=role,gap=g,kind=name,sha=srcsha,size=sim.SIZE,
                           addresses=len(addresses),io=io,seconds=clock("cuda")-start,
                           **{f"control{j}":v for j,v in enumerate(total)}))
                print("complete",i,role,name,g,round(clock("cuda")-bench,3),flush=True)
    table(root/f"source{i}.csv",data)
    print("end",i,flush=True)

if __name__=="__main__":
    root,slot,path=sys.argv[1:]
    run(Path(root),int(slot),Path(path))
