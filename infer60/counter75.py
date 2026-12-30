"""Remaining ambiguity after a purchase, estimated without buying its readings.

A scale mixture of conditional predictions is simulated before purchase.
Conditional variance is measured after updating the law weights on each
such packet. The law-known portion is integrated analytically to reduce
variance. This is a model-relative cost, not a test-truth oracle.
"""
from functools import lru_cache
import torch,numpy as np
from . import shell75 as s,operator75 as a

SAMPLES=96
SEED=750069
EPS=1.e-28


@lru_cache(None)
def normals(device,n):
    # Deterministic stratified draws, shared by all actions and queries.
    from scipy.stats import qmc
    from scipy.special import ndtri
    m=int(np.ceil(np.log2(n)))
    u=qmc.Sobol(33,scramble=True,seed=SEED).random_base2(m)[:n]
    z=ndtri(np.maximum(np.minimum(u[:,1:],1.-1.e-12),1.e-12))
    # Student predictive of a scale-free family, variance normalized.
    y=z[:,:24]*np.sqrt(6./np.sum(z[:,24:]**2,axis=1,keepdims=True))
    return s.array((np.arange(n)+u[:,0])/n,device),s.array(y,device)


@lru_cache(None)
def factor(g,j,device):
    m,c=a.anatomy(g,j,device)
    v=c[:,:24,:24]
    L=torch.linalg.cholesky(.5*(v+v.transpose(-2,-1)))
    chol=torch.linalg.solve_triangular(L,torch.eye(24,dtype=s.D,device=device).expand_as(L),upper=False)
    p=chol.transpose(-1,-2)@chol
    gain=p@c[:,:24,24:]
    intercept=m[:,:,24:]-m[:,:,:24]@gain
    b=s.bank(g,j,device)
    torch.testing.assert_close(torch.cat((intercept,gain),1),b.mu,atol=4.e-5,rtol=1.e-5)
    d=-L.diagonal(dim1=-2,dim2=-1).log().sum(-1)
    return L,p,d


def conditional(g,j,x,w,scale,n=SAMPLES):
    # Flattened pilot [examples,8]. Sample only the innovation part.
    m,c=a.anatomy(g,j,x.device)
    b=s.bank(g,j,x.device)
    L,p,d=factor(g,j,x.device)
    grid,z=normals(x.device,n)
    ids=torch.searchsorted(w.cumsum(1),grid.expand(len(w),-1).contiguous()).clamp_max(len(s.LAWS)-1)
    forecast=(x@m[:,:,:24].permute(1,0,2).reshape(8,-1)).view(len(w),-1,24)
    drawn=(L[ids]@z[None,:,:,None]).squeeze(-1)
    batch=torch.arange(len(w),device=x.device)[:,None]
    u=forecast[batch,ids]+scale[batch,ids,None].sqrt()*drawn
    packet=torch.cat((x[:,None].expand(-1,n,-1),u),-1)
    # Update from the pilot using the ratio of marginal likelihoods.
    loglik,sc=b.evidence(packet)
    pilot=s.bank(g,-1,x.device)
    before=pilot.evidence(x)[0]
    logw=w.clamp_min(1.e-280).log()
    prob=(loglik-before[:,None]+logw[:,None]).softmax(-1)
    means=b.response(packet)
    mu=(prob[...,None]*means).sum(-2,True)
    remain=((means-mu).square().mean(-1)*prob).sum(-1)
    within=(sc*prob)@b.var
    exact=(w*scale)@b.var
    return exact,remain.mean(1),within.mean(1),(within+remain).sqrt().mean(1)


def plans(g,prior,pilot,count=SAMPLES):
    b,x,weights,sigma=a.infer(g,-1,prior,pilot)
    w=weights["Adaptive"]
    res=[]
    for j in range(3):
        out=[torch.stack(conditional(g,j,*row,count),-1)for row in zip(
            x.flatten(0,1).split(16),w.flatten(0,1).split(16),sigma.flatten(0,1).split(16))]
        res.append(torch.cat(out,0).view(*x.shape[:-1],4))
    known,remain,mc,mean=torch.stack(res,-2).unbind(-1)
    assert all(v.isfinite().all()for v in (known,remain,mc,mean))
    return known,remain,mc,mean
