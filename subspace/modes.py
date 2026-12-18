"""Separate observable modes of level and signed motion by their explained variance."""
from functools import lru_cache
import numpy as np
from evolve import panel
from candidate import physics


def basis(cov,sites,target):
    """Decompose universal kriging with an unknown offset into four orthogonal bands.

    sites has a fixed number of time-major inputs. target is a linear transformation
    of all scalars. The squared singular values give absolute variance explained
    by each unit-variance innovation after removing the constant nuisance.
    """
    k = cov[np.ix_(sites,sites)]
    n = len(sites)
    # Contrast coordinates (the last reading is the common reference).
    contrast = np.eye(n)[:,:-1]
    contrast[-1,:] = -1.
    l = np.linalg.cholesky(contrast.T@k@contrast)
    whitener = np.linalg.solve(l,contrast.T).T
    one = np.ones(n)
    a = np.linalg.solve(k,one)
    a /= a.sum()
    # First band includes the generalized least squares prediction of the offset.
    base = a[:,None]*target.sum(0)[None]
    shared = whitener.T @ (cov[sites]@target)
    u,s,v = np.linalg.svd(shared,full_matrices=False)
    v = s[:,None]*v
    z = whitener@u
    # Rank groups are fixed in both exterior and interior problems.
    blocks = np.stack([z[:,i:j]@v[i:j] for i,j in ((0,2),(2,6),(6,14),(14,len(s)))])
    blocks[0] += base
    signal = np.stack([np.square(v[i:j]).sum() for i,j in ((0,2),(2,6),(6,14),(14,len(s)))])
    return blocks,signal/target.shape[1],whitener@whitener.T,2*np.log(np.diag(l)).sum()


def outputs(n,ids):
    a,b = np.eye(n)[ids].reshape(2,-1,n)
    return [.5*(a+b).T,(b-a).T]


def inputs():
    xy=np.argwhere(panel.MASK)
    patch=np.indices((10,10)).reshape(2,-1).T+5
    obs=np.column_stack((np.tile(xy,(5,1)),np.repeat(np.arange(-4,1),15)))
    dst=np.column_stack((np.tile(patch,(2,1)),np.repeat([1,2],100)))
    full=np.vstack((obs,dst))
    pairs,idx=np.unique((full[:,None]-full).reshape(-1,3),axis=0,return_inverse=True)
    for v,noise in physics._laws(pairs.T.astype(float)):
        yield v[idx].reshape(275,275)+noise*np.eye(275)


def partition():
    """Forecast the final two exterior frames and reconstruct 3 disjoint site groups."""
    yield np.arange(45),np.arange(45,75)
    # Each site is completely absent from exactly one of the spatial fits.
    for k in range(3):
        u=np.arange(75)
        yield u[u%3!=k],u[(u>=45)&(u%3==k)]


@lru_cache(1)
def banks():
    collection=[]
    for c in inputs():
        full=np.arange(75)
        a,b=[basis(c,full,v) for v in outputs(275,np.arange(75,275))]
        readout=np.stack((a[0],b[0]))
        energy=np.stack((a[1],b[1]))
        probe=np.zeros((2,2,4,75,15))
        for j,(ids,hold) in enumerate(partition()):
            for endpoint,target in enumerate(outputs(75,hold)):
                p=basis(c[:75,:75],ids,target)[0]
                # Produces raw held-out predictions. Residuals use the held-out labels
                # only after all projections have been constructed.
                probe[int(j>0),endpoint][:,ids[:,None],hold[:len(hold)//2]%15]=p
        collection.append((readout,energy,a[2],a[3],probe))
    return tuple(np.stack(g) for g in zip(*collection))
