"""Paired hidden trajectories from a finite GP model with known conditional law.

Two draws share exactly the exterior observations. These are samples from
a covariance model, without a claim of exact PDE solutions.
"""
from pathlib import Path
import sys
import numpy as np
from evolve import panel
from . import physics


def factors():
    xy=np.argwhere(panel.MASK)
    patch=np.indices((10,10)).reshape(2,-1).T+5
    obs=np.column_stack((np.tile(xy,(5,1)),np.repeat(np.arange(-4,1),15)))
    dst=np.column_stack((np.tile(patch,(2,1)),np.repeat([1,2],100)))
    full=np.vstack((obs,dst))
    delta=full[:,None]-full
    uniq, rev=np.unique(delta.reshape(-1,3),axis=0,return_inverse=True)
    for values,noise in physics._laws(uniq.T.astype(float)):
        c=values[rev].reshape(275,275)
        yield np.linalg.cholesky(.5*(c+c.T)+noise*np.eye(275))


def generate(n=32,seed=81173):
    rng=np.random.default_rng(seed)
    pairs=[]
    for i,l in enumerate(factors()):
        z=rng.standard_normal((n,275))
        a,b=z@l.T,np.hstack((z[:,:75],rng.standard_normal((n,200))))@l.T
        if not np.allclose(a[:,:75],b[:,:75],rtol=0,atol=1.e-12):
            raise ValueError(i)
        x=a[:,:75].reshape(-1,5,15)
        mu=x[:,-1:].mean(2,keepdims=True)
        sd=np.sqrt(((x-mu)**2).mean((1,2),keepdims=True)).clip(1.e-8)
        y=np.stack((a[:,75:],b[:,75:]),1).reshape(-1,2,2,100)
        pairs.append((((x-mu)/sd).astype("f4"),((y-mu[:,None])/sd[:,None]).astype("f4")))
    x,y=map(np.concatenate,zip(*pairs))
    return x,y


if __name__=="__main__":
    x,y=generate()
    with Path(sys.argv[1]).open("xb") as f:
        np.savez(f,readings=x,y=y)
    print(x.shape,y.shape,panel.sha(sys.argv[1]))
