"""Infer a velocity and orientation distribution from the exterior alone.

A pair of consecutive differences is modelled as transport plus independent
innovation. Each covariance is valid for both time slices together.
The increment now is predicted using the same pair that priced the layout.
"""
from functools import lru_cache
import numpy as np,torch
from . import shell75 as s,layout74 as l,adapt74 as h,bridge76 as b
from .passage import factor,difference
from .operator75 import recover
from .band76 import bands
from .registry import ar

EPS=1.e-30
LENGTHS=(.65,1.2,2.,3.4,5.6,8.5,13.,20.,32.,56.)
# Coherence times one spatial shift models advection. Negative temporal
# coherence admits local sign changes without prespecifying a PDE.
DIRECTIONS=tuple((np.cos(k*np.pi/4.),np.sin(k*np.pi/4.))for k in range(8))
SHIFTS=((0.,0.,0.),(0.,0.,.995),(0.,0.,-.78)) + tuple(
    (x*d,y*d,r)for d,r in ((.35,.975),(1.15,.89))for x,y in DIRECTIONS)
ASPECT=((1.,1.),(.35,1.),(1.,.35))
SPECS=tuple((r,x,y,dx,dy,c,e)for r in LENGTHS for x,y in ASPECT
           for dx,dy,c in SHIFTS for e in (3.e-7,.003))
R=len(SPECS)
ctr,rms=b.ctr,b.rms


def covariance(g,j):
    p,_,_=s.sensor(g,max(j,0))
    if j<0:p=p[:9]
    n=9+len(p)
    cell=np.vstack((p[:9],p,l.CORE))
    shift=np.arange(n+16)<9
    r,x,y,a,d,c,e=np.asarray(SPECS).T
    size=r[:,None]*np.stack((x,y),-1)
    move=r[:,None]*np.stack((a,d),-1)
    delta=cell[None].astype('d')+shift[None,:,None]*move[:,None]
    u=delta/size[:,None]
    d2=((u[:,:,None]-u[:,None])**2).sum(-1)
    k=np.exp(-.5*d2)
    k[:,:9,9:]*=c[:,None,None]
    k[:,9:,:9]*=c[:,None,None]
    k[:,np.arange(n),np.arange(n)]+=e[:,None]
    return k,n


class Bank:
    def __init__(self,g,j,device):
        k,n=covariance(g,j)
        pos,self.a,self.b=s.sensor(g,max(j,0))
        if j<0:self.a,self.b=self.a[:9],self.b[:9]
        self.a,self.b=self.a.tolist(),self.b.tolist()
        # Orthogonal contrasts at each time, with the pilot always first.
        # Retain all current increments for the absolute-field candidate.
        z=np.zeros((n-2,n))
        z[:8,:9]=difference(9)
        z[8:,9:]=difference(n-9)
        self.d=s.array(z.T,device)
        self.phi=[]
        for offset in (False,True):
            if offset:
                u=np.zeros((n-2+16,n+16))
                u[:-16,:n]=z
                u[-16:,n:]=np.eye(16)-1./16.
                joint=u@k@u.T
            else:joint=k
            w,ld,m,res=factor(joint,joint.shape[-1]-16)
            def a(v):return s.array(v,device)
            p=w.transpose(0,2,1)@w
            cent=res-res.mean(2,keepdims=True)
            var=cent.diagonal(axis1=1,axis2=2).mean(1).clip(1.e-14)
            self.phi.append((a(p.reshape(R,-1).T),a(ld),a(m.transpose(2,0,1).reshape(m.shape[-1],-1)),a(var)))
        self.k=a(np.asarray(SPECS))
        base=k[:,n:,n:]
        self.total=a((base-base.mean(-1,keepdims=True)).diagonal(axis1=-1,axis2=-2).mean(1))
        self.valid=self.k[:,5]!=0.
        self.iso=self.k[:,1]==self.k[:,2]

    def inputs(self,v):
        q=v.double()
        x=torch.cat((q[...,9:18]-q[...,:9],q[...,self.a]-q[...,self.b]),-1)
        return x,x@self.d

    def evidence(self,x,k):
        p,ld,mu,var=self.phi[k]
        xx=(x[...,None]*x[...,None,:]).flatten(-2)
        amp=x.square().sum(-1,True)
        sc=(xx@p).clamp_min(EPS)
        ll=-.5*(ld+x.size(-1)*(sc/amp.clamp_min(EPS)).log())
        ll=ll-ll.amax(-1,True)
        return torch.where(amp>EPS,ll,0.),sc/(x.size(-1)-2.)


@lru_cache(None)
def bank(g,j,device):return Bank(g,j,device)


def memory(g,h):
    x,y=l.gather(h,g)
    out=[]
    for j in range(3):
        r=bank(g,j,h.device)
        a=r.inputs(x[:,:,j])
        out.append(torch.stack([r.evidence(v,k)[0]for k,v in enumerate(a)],2))
    evidence=torch.stack(out,2).mean(2)
    score=evidence.unflatten(1,(4,5)).mean(2)
    train=score.clamp_min(-36.)
    hold=((train.sum(1,True)-train)/3.).repeat_interleave(5,dim=1)
    return x,y,train.mean(1,True),hold


def posterior(r,v,h):
    p,w=[],[]
    for k,x in enumerate(r.inputs(v)):
        ell,sc=r.evidence(x,k)
        prior=h[:,:,k]
        # Give a separate share of prior mass to the co-located kernel.
        mass=torch.where(r.k[:,3:5].abs().sum(-1)>0.,-1.5,0.)
        a=torch.softmax(.58*ell+.25*prior+mass,-1)
        p.append((x,ell,sc))
        w.append(a)
    return p,w


def fields(g,j,v,hist):
    r=bank(g,j,v.device)
    y,w=posterior(r,v,hist)
    def mean(k,prob):
        x=y[k][0]
        # Average linear maps in partitions for large histories.
        n,t=x.shape[:2]
        out=[]
        for u,z in zip(x.flatten(0,1).split(640),prob.flatten(0,1).split(640)):
            pred=(u@r.phi[k][2]).view(len(u),R,16)
            out.append((z[...,None]*pred).sum(1))
        return torch.cat(out).view(n,t,16)
    def mask(keep):
        x,e,sc=y[0]
        logits=.58*e+.25*hist[:,:,0]
        mass=torch.where(r.k[:,3:5].abs().sum(-1)>0.,-1.5,0.)
        return (logits+mass).masked_fill(~keep,-torch.inf).softmax(-1)
    full=mean(0,w[0])
    z=mean(1,w[1])
    static=mean(0,mask(~r.valid))
    radial=mean(0,mask(r.iso))
    instant=mean(0,(.58*y[0][1]).softmax(-1))
    # Four nested controls: no temporal link, no anisotropy, no
    # historical conditioning, and a separate-unknown-offset fit.
    return torch.stack((full,z+full.mean(-1,True),static,radial,instant),-2)


def pilotrisk(g,pilot,hist):
    r=bank(g,-1,pilot.device)
    y,w=posterior(r,pilot,hist)
    scores=[]
    for k in (0,1):
        sc=w[k]*y[k][2]
        numer=torch.stack([sc@bank(g,j,pilot.device).phi[k][3]for j in range(3)],-1)
        denom=(sc@r.total).clamp_min(EPS)
        scores.append((numer/denom[...,None]).clamp_min(0.).sqrt())
    return torch.stack(scores,-1)
