"""Development-only comparison of exterior evidence and continuation risk.

Profile a constant sensor offset and integrate a shared amplitude.
A held-out block gets its own marginal likelihood ratio. Include it
neither in the conditioning data nor in the choice of a latent law.
"""
import math
import numpy as np
import torch
from . import dispersion as D,plan as A,stress as Z,family


def cases():
    h,_=D.grid(A.MODE)
    i,j,t=h.T
    bands=np.where(i<5,2,np.where(i>=15,3,(j>9).astype(int)))
    normals=(j==4)|(j==15)
    side=(j<=4)|(j>=15)
    # An entire flank, latest frame, both inward layers, or both
    # outer layers are removed, including their early measurements.
    sets=[np.ones(len(h),bool)]
    sets.extend(bands!=k for k in range(4))
    sets.extend([t<0,~normals,(~side)|normals])
    assert len(sets)==8 and all(len(v)==75 and v.sum()>=30 for v in sets)
    return np.stack(sets)


def source(x,sizes=family.LOCAL):
    assert x.shape==(4*sum(sizes),75)
    a=x.astype(float)
    g=D.grid(A.MODE)[0]
    prev=np.where(g[:,2]==-1)[0]
    latest=np.where(g[:,2]==0)[0]
    assert np.array_equal(g[prev,:2],g[latest,:2])
    a-=a.mean(1,keepdims=True)
    a/=np.maximum(a.std(1,keepdims=True),1.e-14)
    diff=a[:,latest]-a[:,prev]
    rate=(diff**2).mean(1)
    cov=[]
    indices=np.arange(0,len(a))
    for take in np.split(indices,np.cumsum(sizes)[:-1]*4):
        # Build broad reference alternatives. A weak isotropic component
        # avoids infinite evidence for small training families.
        for r in np.array_split(take[np.argsort(rate[take])],3):
            b=a[r]
            for noise in (.012,.085):
                cov.append(b.T@b/len(b)+np.eye(75)*(noise**2))
    return np.stack(cov)


def systems(ref,noise=.08,keys=None):
    u,v=D.grid(A.MODE)
    if keys is None:keys=tuple(Z.params(24))
    sizes=[len(ref)]
    packs=[ref]
    for law in ("wave","drift"):
        classes=[]
        for key in keys:
            if key[0]!=law:continue
            x,_=D.matrix(u,v,key)
            classes.append(x@x.T+noise**2*np.eye(len(x)))
        packs.append(np.stack(classes))
        sizes.append(len(classes))
    return np.concatenate(packs),sizes


def spectral(m,keep):
    # Q removes exactly one arbitrary constant offset. Every domain
    # uses the same number of measurements within the block.
    j=np.flatnonzero(keep)
    n=len(j)
    Q=np.linalg.qr(np.column_stack([np.ones(n),np.eye(n)[:,:-1]]))[0][:,1:]
    idx=np.eye(len(keep))[j]
    Q=idx.T@Q
    w=Q.T@m@Q
    R=np.linalg.inv(w)
    logdet=np.linalg.slogdet(w)[1]
    return Q@R@Q.T,logdet,n-1


def tensors(m,keep,device):
    r,d,n=spectral(m,keep)
    # The same symmetric quadratic forms are evaluated for all cases.
    i,j=np.triu_indices(len(keep))
    U=torch.as_tensor(r[:,i,j]*(1.+(i!=j)),device=device,dtype=torch.double)
    return U.contiguous().T,torch.as_tensor(d,device=device),n


def score(x,f,sizes,batch=768):
    m,det,n=f
    i,j=torch.triu_indices(x.size(1),x.size(1),device=x.device)
    y=[]
    for u in x.split(batch):
        a=u.double()
        a=a-a.mean(1,keepdim=True)
        # Global centering is immaterial since the quadratic form
        # annihilates constants. Division here improves conditioning.
        a=a/a.square().mean(1,keepdim=True).sqrt().clamp_min(1.e-28)
        z=(a[:,i]*a[:,j])@m
        s=-.5*(n*(z/n).clamp_min(1.e-20).log()+det)
        v=torch.stack([torch.logsumexp(b,1)-math.log(k)
                  for b,k in zip(s.split(sizes,1),sizes)],1)
        alt=torch.logsumexp(v[:,1:],1)-math.log(2.)
        y.append(torch.stack([alt-v[:,0],v[:,1]-v[:,0],v[:,2]-v[:,0]],1))
    return torch.cat(y)


def evaluate(x,m,sizes):
    values=[]
    for k,keep in enumerate(cases()):
        f=tensors(m,keep,x.device)
        y=score(x,f,sizes)
        if k==0:
            base=y
            values.append(base)
        else:values.append(base-y)
        del f
    return torch.stack(values,1)


def checks():
    g=np.random.default_rng(31812)
    x=torch.from_numpy(g.normal(size=(11,75)))
    v=g.normal(size=(17,75,12))
    m=v@v.transpose(0,2,1)+np.eye(75)*.1
    sizes=[9,6,2]
    for keep in cases():
        f=tensors(m,keep,"cpu")
        z=score(x,f,sizes)
        w=x.clone()
        w[:,~keep]=5.*x[:,~keep]+2.
        torch.testing.assert_close(z,score(w,f,sizes),rtol=1.e-8,atol=1.e-8)
        torch.testing.assert_close(z,score(-.3*x+7.,f,sizes),rtol=1.e-8,atol=1.e-8)
    print("held-out invariance and offset checked")
