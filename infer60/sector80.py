"""Validate transfer on withheld current sensor sectors.

Work within the original packet. Predict each disjoint side from all
other positions, and use a contrast basis on retained observations so
no unknown global offset leaks from a held-out side. Condition a full
response and potential controls by an identical block computation.
"""
from functools import lru_cache
import numpy as np,torch
from . import flow80 as f,shell75 as s,layout74 as l,cov79 as cv
from .passage import difference

D=torch.double
EPS=1.e-62


def rms(x):
    return x.square().mean(-1).clamp_min(EPS).sqrt()


def ctr(x):
    return x-x.mean(-1,True)


def blocks(g):
    xy=s.sensor(g,0)[0]+.5
    # Eight full stations per edge plus one asymmetric landmark. Rotate
    # disjoint groups but always keep the unique landmark in the support.
    ids=np.r_[0:8,9:33]
    u=xy[ids]
    axis=np.abs(u).argmax(1)
    edge=2*axis+(u[np.arange(32),axis]>0)
    side=[ids[edge==i]for i in range(4)]
    assert sorted(np.concatenate(side))==sorted(ids) and all(len(i)==8 for i in side)
    return side


@lru_cache(None)
def charts(g,device):
    ix=blocks(g)
    maps=[]
    for keep in ix:
        obs=np.setdiff1d(np.arange(33),keep)
        p=np.eye(33)[obs].T@difference(25).T
        mean=np.eye(33)[obs].mean(0)
        t=np.eye(33)[keep]-mean
        maps.append((np.kron(np.eye(2),p),np.hstack((t*0.,t))))
    return tuple(torch.tensor(np.stack(z),device=device,dtype=D)for z in zip(*maps))


def standard(q,g):
    m,d=f.observe(q,g)
    return m,d


def crossmat(law,fit):
    p,noise,um,ud=fit
    # Transfer, projection onto reciprocal laws, time reversal and
    # removal of the entire midpoint-to-change cross block.
    tag=p.new_tensor([[1,1,1,1],[1,1,1,0],[1,1,1,-1],[1,1,0,0]])
    u=p[...,None,:,:]*tag[:,:,None]
    cov=law.matrix(u,False)
    k=torch.arange(33,device=p.device)
    j=torch.cat((k,k+49))
    obs=cov.index_select(-2,j).index_select(-1,j)
    dest=law.b@cov[...,-16:,:].index_select(-1,j)
    tgt=law.b@cov[...,-16:,-16:]@law.b
    nug=noise.repeat_interleave(33,-1)
    levels=p.new_tensor((0.,.003,.12))
    C=obs[...,None,:,:]+torch.diag_embed(nug[...,None,None,:]+levels[:,None])
    return C,dest,tgt


def predmap(obs,dest,A):
    C=A.T@obs@A
    D0=dest@A
    L,ok=torch.linalg.cholesky_ex(f.plus(C))
    sol=torch.cholesky_solve(D0.transpose(-1,-2).expand(*L.shape[:-1],dest.shape[-2]),L)
    return A@sol,ok


def testmatrix(law,fit):
    cov,dest,tgt=crossmat(law,fit)
    coef,ok=predmap(cov,dest[...,None,:,:],law.a)
    var=(tgt[...,None,:,:]-dest[...,None,:,:]@coef).diagonal(dim1=-2,dim2=-1).mean(-1)
    A,T=charts(law.g,law.device)
    # Vectorized leave-one-side-out operators. The contrast normalizer
    # uses only the three retained sides in every calibration query.
    C=cov.unsqueeze(-3)
    cond=A.transpose(-1,-2)@C@A
    cross=T@C@A
    L,info=torch.linalg.cholesky_ex(f.plus(cond))
    predictor=A@torch.cholesky_solve(cross.transpose(-1,-2),L)
    truth=T.transpose(-1,-2)
    errmap=predictor-truth
    assert torch.all(ok==0)and torch.all(info==0)
    return coef,var,errmap


def scores(h,q,g,it=24,law=None):
    if law is None:law=f.bank(g,h.device)
    fit=law.learn(*f.getxy(h,g),it)
    return evaluate(law,fit,q)


def evaluate(law,fit,q):
    coeff,var,err=testmatrix(law,fit)
    m,d=standard(q,law.g)
    _,_,a,b=fit
    M,D0=rms(m).unsqueeze(-1),rms(d).unsqueeze(-1)
    cur=torch.cat((m/a,d/b),-1)
    change=torch.cat((m/M,d/D0),-1)
    now=torch.stack((cur,change),-2)
    A,T=charts(law.g,q.device)
    local=rms(torch.einsum("...tj,sjk->...tsk",torch.cat((m,d),-1),A).unflatten(-1,(2,24)))
    am,ad=local.unbind(-1)
    # [batch, query, side, feature]. For the second standardization
    # normalize with retained measurements only.
    pos=torch.cat((m[...,None,:]/am[...,None],d[...,None,:]/ad[...,None]),-1)
    packet=torch.stack((cur.unsqueeze(-2).expand_as(pos),pos),-3)
    scaled=torch.stack((b.expand_as(ad),ad),-2)
    error=torch.einsum("...tmsj,...vcsjk->...tmvcsk",packet,err)*scaled[...,None,None,:,None]
    truth=torch.cat((m,d),-1)@T[0].T
    base=torch.einsum("...tj,skj->...tsk",torch.cat((m,d),-1),T)
    raw=torch.einsum("...tmj,...vcjk->...tmvck",now,coeff)
    unit=torch.cat((b.expand_as(D0),D0),-1)
    out=raw*unit[...,None,None,None]
    return out,error,base,var,law.checks(fit)


def criteria(obs,exponent=9.):
    out,error,truth,var,meta=obs
    # Charge absolute and sample-normalized risk. An unconvincing set of
    # candidates competes with zero at full cost.
    cost=rms(error).mean(-1)
    ref=rms(truth).mean(-1).unsqueeze(-1)
    risk=cost.flatten(-3)/ref.clamp_min(EPS)
    y=out.flatten(-4,-2)
    wt=(-exponent*(risk+.08).log()).softmax(-1)
    voted=(wt[...,None]*y).sum(-2)
    w=1./(1.+((risk*wt).sum(-1,True)/.92).pow(10.))
    return voted,w*voted,risk
