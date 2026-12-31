"""Paired-location and time exclusions for one-step RMS correction.

An independent Gemini Carbon High consultation suggested the external
multipoles, metric step, two-way dispersion heuristic and blocked veto.
We implement the centered task in double precision. Three uniform modes
have zero action. No continuous rotation equivariance assumption.
"""
from functools import lru_cache
import torch,numpy as np
from . import lens142 as m,bands114 as bands,layout74 as l,shell75 as shell
from .design80 import ctr,rms

EPS=1.e-24
NAMES=("Carbon","NoBlock","NoDispersion","Plain","Loose","Acceleration","Shells",
       "Harmonic","Win","Copy","Predict","Negative","Half","H53")


@lru_cache(None)
def geometry(g,dev):
    coords=shell.sensor(g,0)[0]+.5
    sites=np.asarray(l.CORE)+.5
    def basis(a):
        x,y=a.T
        return np.stack((x**0,x,y,x*x-y*y,2*x*y),-1)
    def fit(points):
        X=basis(points/g)
        return np.linalg.solve(X.T@X+1.e-4*np.eye(5),X.T).T
    B=basis(sites/1.5)
    def convert(x):return torch.as_tensor(x,device=dev,dtype=torch.double)
    def transfer(A):return convert(np.stack([A[:,1:3]@B[:,1:3].T,A[:,3:]@B[:,3:].T],0))
    # A complete panel and 20 distinct location/time omissions.
    j=np.arange(20)//5
    w=np.arange(20)%5
    mask=(j[None]!=j[:,None])&(w[None]!=w[:,None])
    assert np.all(mask.sum(1)==12)
    masks=convert(np.r_[np.ones((1,20)),mask])
    groups=[convert(np.eye(k)[i].T)for k,i in ((4,j),(5,w))]
    return bands.masks(dev),transfer(fit(coords)),transfer(fit(coords[:9])),masks,groups


def dictionary(x,g,prior):
    P,A,B,_,_=geometry(g,x.device)
    _,i,j=shell.sensor(g,0)
    change=x[...,i].double()-x[...,j].double()
    accel=change[...,:9]-(x[...,j[:9]].double()-x[...,:9].double())
    project=lambda a,v:ctr(torch.einsum("bti,kij->btkj",a,v))
    return torch.cat((project(prior,P),project(change,A),project(accel,B)),-2)


def solve(phi,r,g,lam=.25,fold="both",relative=.000003):
    # phi: record x 20 x mode x 16. Every fit estimates its own unit of
    # measurement from its training addresses, including its smoothing scale.
    B,T,K,N=phi.shape
    _,_,_,M,groups=geometry(g,phi.device)
    if fold!="both":
        G=groups[0 if fold=="site"else 1]
        M=torch.cat((M[:1],1.-G.T@G))
    A=M/M.sum(1,True)
    scale=(rms(r)+.12*rms(phi).mean(-1))@A.T
    size=scale.clamp_min(EPS)
    unit=phi[:,None]/size[...,None,None,None]
    target=r[:,None]/size[...,None,None]
    q=(rms(target).square()+relative**2).sqrt()
    scale0=q.reciprocal()
    prod=(unit*target[:,:,:,None]).mean(-1)*scale0[...,None]
    gram=(unit@unit.transpose(-1,-2))*(scale0[...,None,None]/16.)
    # The held-out data affect neither covariance nor scaling.
    vector=(prod*A[None,:,:,None]).sum(2)
    metric=(gram*A[None,:,:,None,None]).sum(2)
    diag=metric.diagonal(dim1=-1,dim2=-2)
    metric+=torch.diag_embed(lam*(diag+1.e-8))
    L=torch.linalg.cholesky(metric)
    Z=torch.linalg.solve_triangular(L,prod.transpose(2,3),upper=False).transpose(2,3)
    v=(Z*A[None,:,:,None]).sum(2)
    nu=v.norm(dim=-1)
    lev=(gram*torch.cholesky_inverse(L)[:,:,None]).sum((-1,-2)).clamp_min(0.)
    mean=(lev*A[None]).sum(2)
    dispersion=0.
    gamma=0.*mean+1.
    for G in groups:
        area=G[None]*M[:,None]
        n=area.sum(-1)
        W=area/n.clamp_min(1.)[...,None]
        Z0=W[None]@Z
        err=(Z0-v[:,:,None]).square().sum(-1)
        weight=(n>0.).double()
        dispersion=dispersion+(err*weight).sum(-1)/weight.sum(-1)
        s=(W[None]@lev[...,None])[...,0].amax(-1)/mean.clamp_min(EPS)
        gamma=torch.maximum(gamma,s)
    tau=dispersion.sqrt()
    z=torch.cholesky_solve(vector[...,None],L)[...,0]
    shrink=(1.-tau/nu.clamp_min(EPS)).clamp_min(0.)
    delta=z/gamma[...,None]
    return delta*shrink[...,None],delta,nu,tau,gamma


def step(phi,r,g,**options):
    x,d,nu,tau,gamma=solve(phi,r,g,**options)
    def held(a):
        v=torch.einsum("btki,btk->bti",phi,a[:,1:])
        gain=rms(r)-rms(r-v)
        mass=rms(r).sum(1).clamp_min(EPS)
        return gain.sum(1)/mass
    gain=held(x)
    safe=x[:,0]*(gain>0.)[:,None]
    raw=d[:,0]*(held(d)>0.)[:,None]
    details=torch.stack((nu[:,0],tau[:,0],gamma[:,0],gain,held(d),
                        (safe.abs().sum(1)>0.).double()),-1)
    return safe,x[:,0],raw,d[:,0],details


def core(h,q,g,prior,all0=False):
    x,y=l.gather(h,g)
    assert x.shape[1:]==(20,3,75)
    combo=torch.cat((x[:,:,0],q),1)
    raw=dictionary(combo,g,prior)
    ref=prior[:,20:]
    err=ctr(y-prior[:,:20])
    raw=raw[:,:,:5]
    ans,free,damp,full,details=step(raw[:,:20],err,g)
    def pred(delta,phi=raw):
        return ctr(ref+torch.einsum("btkj,bk->btj",phi[:,20:],delta))
    if not all0:return pred(ans),details
    def alternate(phi,**opts):
        return pred(step(phi[:,:20],err,g,**opts)[0],phi)
    more=dictionary(combo,g,prior)
    az=pred(full)
    before=pred(ans)
    z=step(raw[:,:20],err,g,lam=.045)[0]
    body=[before,pred(free),pred(damp),az,pred(z),alternate(more),
          alternate(raw[:,:,:3]),alternate(raw[:,:,3:]),alternate(raw,fold="time"),
          alternate(raw,fold="site"),pred(.5*full),2.*ref-before,.5*(ref+before),ref]
    val=torch.stack(body,2)
    assert val.size(2)==len(NAMES)
    assert val.isfinite().all()and details.isfinite().all()
    return val,details
