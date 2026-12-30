"""External spatial contrasts, fitted from all recorded offsets.

Model the increment, not the level. Unknown directions, lengths, aspect
ratios, spectral widths, and noise scales are nuisance parameters.
Each block likelihood is a score. Correlated scores are tempered.
"""
from functools import lru_cache
import numpy as np
import torch
from scipy.special import j0
from . import layout74 as l, shell75 as s, adapt74 as base
from .passage import difference,factor

EPS=1.e-40
RADII=(.045,.065,.09,.122,.162,.21,.27,.345,.435,.535,.655,.8,1.04,1.45,2.1)
WIDTH=(.18,.37,.68)
NOISE=(1.e-8,1.e-5,.008)
AXES=((1.,0.),)+tuple((r,k*np.pi/8.)for r in (1.7,3.,6.)for k in range(8))
K=len(RADII)*len(WIDTH)*len(NOISE)*len(AXES)
D=torch.double


@lru_cache(None)
def offsets(g):
    # 81 exterior sites, 16 historical proxy cells, all with two latest times.
    grids=[s.sensor(g,j)[0]for j in range(3)]
    pts=np.vstack([grids[0],grids[1][9:],grids[2][9:],l.CORE])
    assert len(pts)==len(set(map(tuple,pts)))==97
    ids={tuple(pt):i for i,pt in enumerate(pts)}
    at=[np.asarray([ids[tuple(a)]for a in grid])for grid in grids]
    xy,_,_=l.past(g)
    lookup={tuple(a):i for i,a in enumerate(xy)}
    h=np.array([[[lookup[x+u,y+v,t] for x,y in pts] for t in l.END]for u,v in l.SHIFTS])
    z=np.array([[[lookup[x+u,y+v,t-1] for x,y in pts] for t in l.END]for u,v in l.SHIFTS])
    assert set(h.flat).isdisjoint(z.flat)
    return pts,at,h.reshape(-1,97),z.reshape(-1,97)


def kernels(g):
    # An exact-in-angle Gaussian annulus in stretched frequency coordinates.
    pts=offsets(g)[0]
    delta=pts[:,None]-pts[None]
    off,rev=np.unique(delta.reshape(-1,2),axis=0,return_inverse=True)
    a,t=np.array(AXES).T[:,:,None]
    u=off[:,0]*np.cos(t)+off[:,1]*np.sin(t)
    v=(off[:,0]*np.sin(t)-off[:,1]*np.cos(t))/a
    dist=np.hypot(u,v)
    # Evaluate using a small table of radial Bessel moments. On this grid
    # degree-3 interpolation has error far below the smallest nugget.
    from scipy.interpolate import CubicSpline
    grid=np.arange(0.,float(dist.max())*max(RADII)+.01,.0015)
    val=np.zeros((len(WIDTH),len(RADII),len(AXES),len(off)))
    r=np.asarray(RADII)[:,None,None]*dist
    u=np.linspace(-4.,4.,65)
    for k,w in enumerate(WIDTH):
        rho=(1.+u*w).clip(min=0.)
        prior=rho*np.exp(-u*u*.5)
        table=j0(grid[:,None]*rho)@(prior/prior.sum())
        val[k]=CubicSpline(grid,table)(r)
    value=val[...,rev.ravel()].reshape(-1,97,97)
    return value


def contrast(c,keep):
    # For the pilot and real packet, the same 16 latent cells have no noise.
    # Historical trials do have noise at the 16 observed proxy cells.
    n=len(keep)
    latent=n<97
    idx=np.r_[keep,81:97]if latent else keep
    mat=c[:,idx][:,:,idx]
    d=np.zeros((n-1+16*int(latent),len(idx)))
    d[:n-1,:n]=difference(n)
    if latent:d[n-1:,n:]=np.eye(16)-1./16.
    val=d@mat@d.T
    val=np.repeat(val,len(NOISE),axis=0)
    ids=np.arange(n-1)
    val[:,ids,ids]+=np.tile(NOISE,len(c))[:,None]
    return val,d[:n-1,:n].T


class Law:
    def __init__(self,g,device):
        c=kernels(g)
        gpu=lambda v:torch.as_tensor(np.ascontiguousarray(v),device=device,dtype=D)
        self.maps=[]
        gaps=[np.arange(97),np.arange(9),*offsets(g)[1]]
        for keep in gaps:
            v,d=contrast(c,keep)
            m=len(keep)-1
            W,ld,F,V=factor(v,m)
            P=W.transpose(0,2,1)@W
            var=V.diagonal(axis1=-2,axis2=-1).sum(-1)/16.
            assert np.isfinite(ld).all()and var.min()>-1.e-8
            self.maps.append((gpu(d),gpu(P.reshape(K,-1).T),gpu(ld),
                       gpu(F.transpose(2,0,1).reshape(m,-1)),gpu(var.clip(min=1.e-16))))
        a,t=np.asarray(AXES).T
        self.iso=gpu(np.tile(np.repeat(a==1.,len(NOISE)),len(WIDTH)*len(RADII))).bool()
        self.prior=torch.where(self.iso,0.,-np.log(8.)).double()
        self.var=torch.stack([b[-1]for b in self.maps[2:]],1)
        self.g=g
        self.x,self.y=[torch.as_tensor(u,device=device)for u in offsets(g)[-2:]]
        self.basis=[s.sensor(g,j)[1:]for j in range(3)]

    def estimate(self,k,values):
        d,prec,ld,mu,var=self.maps[k]
        x=values@d
        n=x.size(-1)
        scale=x.square().sum(-1,True)
        x2=(x[...,None]*x[...,None,:]).flatten(-2)
        q=(x2@prec).clamp_min(EPS)
        ll=-.5*(ld+n*(q/scale.clamp_min(EPS)).log())
        ll=ll-ll.amax(-1,True)
        return x,torch.where(scale>EPS,ll,0.),q/(n-2.)

    def support(self,h):
        v=h[:,self.x].double()-h[:,self.y].double()
        ll=self.estimate(0,v)[1].unflatten(1,(4,5))
        # Pool nearby windows without treating them as independent measurements.
        block=ll.clamp_min(-140.).mean(2)
        return block

    def predict(self,j,v,signal):
        hi,lo=self.basis[j]
        inc=v[...,hi].double()-v[...,lo].double()
        x,e,_=self.estimate(2+j,inc)
        p=.76*e+.32*signal
        logits=torch.stack((p+self.prior,(p+self.prior).masked_fill(~self.iso,-torch.inf),
                          .76*e+self.prior,.32*signal+self.prior+0.*e),-2)
        weight=logits.softmax(-1)
        out=(x@self.maps[2+j][3]).unflatten(-1,(K,16))
        return weight@out

    def risk(self,pilot,hist):
        v=pilot[...,18:27].double()-pilot[...,9:18].double()
        x,e,q=self.estimate(1,v)
        p=.63*e+.32*hist
        logits=torch.stack((p+self.prior,(p+self.prior).masked_fill(~self.iso,-torch.inf),
                         .63*e+self.prior,.32*hist+self.prior+0.*e),-2)
        weights=logits.softmax(-1)*q[...,None,:]
        risk=(weights@self.var).clamp_min(EPS).sqrt()
        return risk/risk.mean(-1,True).clamp_min(EPS)


@lru_cache(None)
def bank(g,device):return Law(g,device)
