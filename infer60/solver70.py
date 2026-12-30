"""H70 held-out wave solver, independent of the numerical training set.

Velocity from the named public release. Pressure is generated locally on
the cluster by this solver and must not be attributed to the publisher.
"""
from pathlib import Path
import io,zipfile
import numpy as np
import torch
from torch.nn import functional as F
from .fetch70 import SOURCE

CLASSES=("CurveFault_A","CurveFault_B","FlatVel_A","FlatVel_B","Style_A","Style_B")
REPS=12
T=97
SIDE=192


def cases(home):
    with zipfile.ZipFile(home/SOURCE/"WAVE_FNO.zip")as z:
        docs={}
        for i,kind in enumerate(CLASSES):
            prefix="WAVE_FNO/DATA/"+kind+"/"
            files=sorted(s for s in z.namelist()if s.endswith(".npy")and s.startswith(prefix))
            assert len(set(files))==len(files)==36
            for j,name in enumerate(files[:REPS]):
                doc=dict(family=i,group=kind,file=name,index=(37*j+11)%500,seed=703901+100*i+j)
                assert z.getinfo(name).file_size==9800128
                v=np.load(io.BytesIO(z.read(name)),allow_pickle=False)
                assert v.shape==(500,70,70)and v.dtype==np.dtype("<f4")
                field=v[doc["index"]].copy()
                assert np.isfinite(field).all()and field.min()>0.
                yield doc,field


def wave(speed,seeds):
    """Finite differences for p_tt + eta p_t = c^2 Laplacian(p).

    The variable speed is positive and scaled by its own maximum. The
    24-cell absorbing rim is outside the target. Zero exterior padding.
    """
    n=len(speed)
    assert speed.shape==(n,70,70)
    dev=speed.device
    c=F.interpolate(speed[:,None],size=(SIDE,SIDE),mode="bilinear",align_corners=True)[:,0]
    c=.42*c/c.amax((-1,-2),True)
    assert c.min()>0. and c.max()<.43
    grid=torch.arange(SIDE,device=dev,dtype=speed.dtype)
    x,y=grid[:,None],grid[None,:]
    d=torch.minimum(torch.minimum(x,SIDE-1-x),torch.minimum(y,SIDE-1-y))
    eta=(1.-d/24.).clamp_min(0.).square()*.18
    z=np.stack([np.random.default_rng(k).random((5,5))for k in seeds])
    params=torch.tensor(z,device=dev,dtype=speed.dtype)
    p0=torch.zeros_like(c)
    for k in range(5):
        i,j,w,amp,shape=params[:,k,:,None,None].unbind(1)
        r=((x-28.-136.*i).square()+(y-28.-136.*j).square())/(2.4+7.*w).square()
        p0+=(2.*amp-1.)*(1.-shape*r)*(-.5*r).exp()
    def op(z):
        v=F.pad(z,(1,1,1,1))
        return c.square()*(v[:,1:-1,:-2]+v[:,1:-1,2:]+v[:,:-2,1:-1]+v[:,2:,1:-1]-4.*z)
    prev=p0+.5*op(p0)
    p=p0
    result=[]
    for step in range(160+3*(T-1)+1):
        if step>=160 and (step-160)%3==0:result.append(p)
        p,prev=(2.*p-(1.-.5*eta)*prev+op(p))/(1.+.5*eta),p
    out=torch.stack(result,1)
    assert out.shape==(n,T,SIDE,SIDE)and out.isfinite().all() and out.abs().max()<25.
    return out


@torch.no_grad()
def waves(home):
    # Small batches on cluster CPUs. Fix float64 before rounding the fields
    # once to float32, so the scored field matches the measurement precision.
    data=list(cases(home))
    assert len(data)==72
    for start in range(0,len(data),6):
        rows=data[start:start+6]
        speeds=torch.tensor(np.stack([x for _,x in rows]),dtype=torch.double)
        allp=wave(speeds,[d["seed"]for d,_ in rows]).float().numpy()
        for (d,x),v in zip(rows,allp):yield d,x,v
