"""Independent synthetic banks on the fixed exterior aperture.

Each 4-row batch block shares a geometry in the new analytic sweeps.
Each single pressure row has its own initial condition and coefficient
draw. Blocks never imply interventions for training the new readers.
"""
import math,time
from pathlib import Path
import torch
import numpy as np
from inverse29.generators import Draw,grid
from aperture32 import sources,data
from continuum25 import quartet as Q
from escape30 import curriculum

MODE="Thermal1Now"


def save(dest,v,**info):
    assert v.shape[1:]==(4,235) and np.isfinite(v).all() and v.dtype==np.float32
    assert not dest.is_file()
    tmp=dest.with_suffix(".part")
    with tmp.open("wb")as f:
        np.savez(f,values=v,**info)
    tmp.rename(dest)


@torch.no_grad()
def iid(layer,n,seed,b,device="cuda",check=False,variant=0):
    u,c,cut=Q.wave_quartet(layer,n,b,seed,device)
    # Use the independent starts instead of all perturbations on a start.
    # Alternate a local intervention and an unaltered log-speed midpoint.
    u=u.reshape(b,4,n,n)
    c=c.reshape(b,4,n,n)
    m=variant%4
    amp=u[:,0]if m!=3 else u[:,2]
    if m in (0,1):v=torch.sqrt(c[:,0]*c[:,1])
    else:
        ix=torch.arange(b,device=device)
        v=c[ix,ix%2]
    u=amp.contiguous()
    v=v.contiguous()
    dt=(1.,1.,.97,1.035,1.,1.,1.,1.)[variant%8]
    Q.wave.MAX_SPEED=1.85
    step,sub=Q.wave.solver(u,v,dt,check)
    a=Q.area(n,device)
    history=[]
    for k in range(cut+3):
        if k>=cut-4:history.append(a@u@a.T)
        if k<cut+2:
            for _ in range(sub):u=step()
    r=sources.read_frames(torch.stack(history,1))
    idx=torch.tensor(np.r_[data.FIXED,333:493],device=device,dtype=torch.long)
    return r.index_select(-1,idx).reshape(b//4,4,235)


def pressures(folder,split="Study",device="cuda",batches=None,batch=128):
    assert split in ("Study","Cal","Check")
    off=("Study","Cal","Check").index(split)
    if batches is None:batches=[1024,48,48][off]
    side=[(100,120,128,140,128,128,120,128),
          (128,120,100,140,128,128,128,120),
          (96,144,112,96,144,112,144,96)][off]
    torch.set_num_threads(1)
    for l,label in enumerate(("Layer","Gauss")):
        seed=34000013+off*20000+l*5000
        dest=folder/(label+split+".npz")
        if dest.exists():continue
        t=time.monotonic()
        values=[]
        with curriculum.exact():
            for j in range(batches):
                n=side[j%8]
                variant=(j//8+j)%8
                a=iid(l==0,n,seed+j,batch,device,check=j==0,variant=variant)
                assert torch.isfinite(a).all() and a.abs().max()<15.
                values.append(a.cpu().numpy())
                if j%64==63 or j in (0,7):
                    print(label,split,j+1,batches,round(time.monotonic()-t,2),flush=True)
        save(dest,np.concatenate(values,0),side=side,seed=seed,batch=batch,batches=batches)
