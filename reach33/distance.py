"""Exact displacement of the existing array, keeping the response fixed.

Move each whole flank along its normal. Hence each delay and every
pair of tangential sites on a flank remain the same. A smaller blind
region is a mechanism control, not the original task.
"""
import numpy as np
from threadpoolctl import threadpool_limits
from . import aperture,contrast as C
from aperture32 import data as D,gaussian as G


def move(d):
    grid=D.GRID[D.FIXED].copy().astype(int)
    sign=np.where(grid[:,:2]>=15,1,np.where(grid[:,:2]<5,-1,0))
    assert (np.abs(sign).sum(1)==1).all()
    grid[:,:2]+=sign*d
    assert grid[:,:2].min()>=0 and grid[:,:2].max()<=19
    assert len(set(map(tuple,grid)))==75
    assert np.all(np.abs(grid[:,:2]-9.5).max(1)>=5.5+d)
    return grid


def sample(crop):
    coords=np.vstack([move(d)for d in range(-3,4)])
    i,j,t=coords.T
    items=[]
    for q in aperture.windows(crop):
        a=q[:,:, :,4+t,i,j]
        b=q[:,:,:,6,8:12,8:12]-q[:,:,:,5,8:12,8:12]
        items.append(np.concatenate((a,b.reshape(*a.shape[:-1],16)),axis=-1))
    z=np.stack(items)
    assert z.shape==(96,8,4,4,541)
    return z


def run(crop,dest):
    with threadpool_limits(1):
        a=sample(crop)
        out=[]
        for axis,w,v in C.windows(a):
            y=v[:,-16:]
            groups=np.repeat(np.arange(6),256)
            for d in range(-3,4):
                x=v[:,75*(d+3):75*(d+4)]
                for ridge in (.003,.1,1.,8.):
                    p=C.crossfit(x,y,groups,move(d),ridge)
                    # No record from an evaluated run contributes to the fit.
                    err=G.rms(y-p)
                    ref=G.rms(y)
                    score=100*(1.-err.reshape(6,-1).mean(1)/ref.reshape(6,-1).mean(1))
                    out.append(dict(section=axis,width=w,offset=d,blind=10+2*d,
                        ridge=ridge,**G.stats(y,p),positive=int((score>0.).sum()),
                        **{"run"+str(i):r for i,r in enumerate(score)}))
            print("completed",axis,w,[round(float(q["skill"]),2)
                  for q in out[-28:]if q["ridge"]==1.],flush=True)
        G.save(dest,out)
