"""Dynamics estimated from exterior finite differences, without a system ID.

The observation may have arbitrary unknown offsets at each time. Fit
the law of spatial contrasts of one increment, then condition a model
of lagged increments on the middle observation. No labels in this file.
"""
from functools import lru_cache
import numpy as np
import torch
from scipy.special import j0
from . import layout74 as l
from .passage import difference,factor

EPS=1.e-28
D=torch.double
RADII=(.044,.065,.09,.125,.17,.23,.31,.42,.56,.75,1.,1.35,1.85,2.6)
WIDTHS=(.12,.26,.46,.9)
NOISE=(2.e-8,2.e-5,.004,.11)
LAWS=tuple((r,w,e)for r in RADII for w in WIDTHS for e in NOISE)


def sensor(g,j):
    sites=l.array(g)[j]
    pos={tuple(row):i for i,row in enumerate(sites)}
    pairs=[(idx,pos[(x,y,-1)])for idx,(x,y,t)in enumerate(sites)if t==0]
    a,b=np.asarray(pairs).T
    assert len(a)==33 and np.array_equal(a[:9],np.arange(18,27))
    return sites[a,:2],a,b


def shell(sites):
    # Positive discrete quadrature of a radial spectral law. J0 averages
    # the angular part exactly on the Euclidean plane.
    v=np.linalg.norm(sites[:,None]-sites[None,:],axis=-1)
    r,rev=np.unique(v,return_inverse=True)
    out=[]
    x=np.linspace(-3.8,3.8,57)
    for rad in RADII:
        for width in WIDTHS:
            freq=rad*(1.+width*x)
            mass=np.where((freq>0.)&(freq<3.14),freq*np.exp(-.5*x*x),0.)
            a=j0(r[:,None]*freq)@(mass/mass.sum())
            val=a[rev].reshape(v.shape)
            for noise in NOISE:out.append(val)
    return np.stack(out)


def array(a,device):return torch.as_tensor(a,device=device,dtype=D).contiguous()


def mean_diag(x):return x.diagonal(dim1=-2,dim2=-1).mean(-1)


class Family:
    def __init__(self,g,j,device,short=False):
        xy,a,b=sensor(g,j)
        if short:xy,a,b=xy[:9],a[:9],b[:9]
        self.a,self.b=a.tolist(),b.tolist()
        n=len(a)
        m=n-1
        center=np.asarray(l.CORE)
        loc=np.vstack((xy,center))
        joint=shell(loc)
        ids=np.arange(n)
        joint[:,ids,ids]+=np.asarray([z[-1]for z in LAWS])[:,None]
        v=np.zeros((m+16,n+16))
        v[:m,:n]=difference(n)
        v[m:,n:]=np.eye(16)-1./16.
        cov=v@joint@v.T
        w,ld,h,res=factor(cov,m)
        self.prec=array((w.transpose(0,2,1)@w).reshape(-1,m*m).T,device)
        self.mu=array(h.transpose(0,2,1),device)
        self.det=array(ld,device)
        self.res=array(res,device)
        self.var=mean_diag(self.res).clamp_min(EPS)
        self.total=mean_diag(array(cov[:,m:,m:],device)).clamp_min(EPS)
        self.d=array(v[:m,:n].T,device)
        self.m=m
        self.gain=(1.-self.var/self.total)
        assert self.gain.min()>-1.e-7
        self.rad=array([z[0]for z in LAWS],device)
        self.sigma=array([z[2]for z in LAWS],device)

    def features(self,v):
        q=v[...,self.a].double()-v[...,self.b].double()
        return q@self.d

    def evidence(self,x):
        m=self.m
        xx=(x[...,None]*x[...,None,:]).flatten(-2)
        sc=(xx@self.prec).clamp_min(EPS)
        avg=x.square().sum(-1,True).clamp_min(EPS)
        z=-.5*(self.det+m*(sc/avg).log())
        z=z-z.amax(-1,True)
        return torch.where(avg>EPS,z,0.),sc/(m-2)

    def response(self,x):
        return (x@self.mu.permute(1,0,2).reshape(self.m,-1)).unflatten(-1,(-1,16))


@lru_cache(None)
def bank(g,j,device):return Family(g,max(j,0),device,j<0)


def fit(g,history):
    # Histories in different layouts have shared pilot addresses.
    # Composite evidence is pooled, not treated as independent.
    x,y=l.gather(history,g)
    evid=[]
    for j in range(3):
        b=bank(g,j,history.device)
        v=b.features(x[:,:,j])
        evid.append(b.evidence(v)[0])
    score=torch.stack(evid,2).mean(2)
    groups=score.unflatten(1,(4,5)).mean(2)
    return groups


def center(x):return x-x.mean(-1,True)


def rms(x):return x.square().mean(-1).sqrt()


def measures(prior,signal):
    current=signal.softmax(-1)
    average=prior.mean(1,True)
    support=average.softmax(-1).expand_as(current)
    return {"Local":current,"Past":support,
            "Pool":(signal+average).softmax(-1),
            "Diffuse":((signal+average)*.20).softmax(-1),
            "Forget":(signal+.15*average).softmax(-1),
            "Global":(signal+4.*average).softmax(-1)}


def read(g,j,h,v):
    b=bank(g,j,v.device)
    x=b.features(v)
    means=b.response(x)
    ell,scale=b.evidence(x)
    out={}
    for name,w in measures(h,ell).items():
        mu=(means*w[...,None]).sum(-2)
        out[name]=mu
    return out


def buy(g,h,pilot):
    b=bank(g,-1,pilot.device)
    x=b.features(pilot)
    ell,scale=b.evidence(x)
    post=torch.stack([bank(g,j,pilot.device).var for j in range(3)],1)
    return {k:((w*scale)@post).argmin(-1)for k,w in measures(h,ell).items()}
