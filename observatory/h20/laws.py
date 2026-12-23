"""Joint exterior-interior covariance laws with unknown amplitude per trajectory."""
import numpy as np
from .stream import N,D,GRID,PILOT

def samples(x):
    # Quotient by an arbitrary constant. The first scalar sets the origin.
    w=x.astype(np.float64).copy()
    raw=w[:,:N]
    sd=raw.std(1)
    raw-=raw[:,:1].copy()
    w/=np.maximum(sd,1e-12)[:,None]
    # Limit training influence of impulsive trajectories with no exterior energy.
    w/=np.maximum(1,np.sqrt(np.mean(w[:,N:]**2,axis=1))/3.)[:,None]
    return w[sd>1e-12]

def pairs():
    r=np.asarray(GRID)
    dx=r[None,:,:]-r[:,None,:]
    i,j=np.triu_indices(N,1)
    d=dx[i,j]
    sep=np.hypot(d[:,0],d[:,1])
    tau=np.abs(d[:,2])
    for mask in [(sep==0)&(tau==t) for t in (1,2,4,8,12)]+[
            (tau==0)&(sep>lo)&(sep<=hi) for lo,hi in ((0,1),(1,2),(2,4),(4,8),(8,12))]+[
            (tau==0)&(np.abs(d[:,u])==1)&(d[:,1-u]==0)for u in (0,1)]:
        if not mask.any():raise ValueError("geometry")
        yield i[mask],j[mask]

def features(w):
    # A purely spatial or temporal variogram. It cannot access a simulator tag.
    return np.stack([np.log(np.mean((w[:,i]-w[:,j])**2,axis=1)+1e-6)
                     for i,j in pairs()],axis=1)

def kmeans(x,k,seed):
    if len(x)<k:raise ValueError(k)
    a=(x-x.mean(0))/x.std(0).clip(1e-4)
    g=np.random.default_rng(seed)
    centers=a[g.choice(len(a),k,replace=False)]
    for _ in range(30):
        d=(centers**2).sum(1)-2*a@centers.T
        group=d.argmin(1)
        for i in range(k):
            if (group==i).sum()<2:raise ValueError("empty component")
            centers[i]=a[group==i].mean(0)
    return group

def train(data,kind="source",components=8,ridge=0.0003,shrink=0.,seed=197):
    if not 0<=shrink<=1 or ridge<=0:raise ValueError("regularization")
    banks=[samples(np.asarray(x))for x in data]
    if min(map(len,banks))<D:raise ValueError("small source")
    if kind=="source":
        covs=[w.T@w/len(w)for w in banks]
        pi=np.ones(len(banks))/len(banks)
    elif kind in ("learned","pooled"):
        w=np.vstack(banks)
        weight=np.concatenate([np.full(len(q),1./len(q))for q in banks])
        group=kmeans(features(w),components,seed)if kind=="learned"else np.zeros(len(w),int)
        pi=np.bincount(group,weights=weight)
        pi/=pi.sum()
        covs=[]
        for i in range(len(pi)):
            v=w[group==i]
            mass=weight[group==i]
            covs.append((v.T*mass)@v/mass.sum())
    else:raise KeyError(kind)
    cov=np.stack(covs)
    cov=(1-shrink)*cov+shrink*np.einsum("k,kij->ij",pi,cov)[None]
    # White uncertainty in the original observations *before* subtracting
    # the anchor gives I+11' in the coordinates of the contrast.
    cov[:,1:N,1:N]+=ridge*(np.eye(N-1)+1)
    cov[:,N:,N:]+=ridge*np.eye(D-N)
    np.linalg.cholesky(cov[:,1:,1:])
    return cov,pi
