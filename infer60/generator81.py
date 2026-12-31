"""Discover derivative generators from exterior proxy windows.

Within the 16-site proxy centers estimate a first/second order generator
directly by local polynomials. Link the measured spatial field to the
increment through the estimated transfer in a Gaussian basis. An even
counterfactual keeps the marginal covariance of changes fixed.
"""
from functools import lru_cache
import numpy as np
import torch
from . import shell75 as s, layout74 as l, network80 as n
from . import cov79 as cv,flow80 as f
from .passage import difference

EPS=1.e-60
D=torch.double
SCALES=(1.4,2.1,3.2,4.8,7.2,10.8,16.,24.,36.)
LEVELS=(.00001,.002,.06)
HYP=("Generator","Even","Reverse","Spatial")
ALT=("Velocity","Quadratic","Robust")
SITE=np.asarray(l.CORE,dtype=np.float64)+.5


def rms(t,axis=-1):
    return t.square().mean(axis).clamp_min(EPS).sqrt()


def ctr(t):return t-t.mean(-1,True)


def tensor(x,device):
    return torch.tensor(np.ascontiguousarray(x),device=device,dtype=D)


def basis(x,y):
    return np.stack((x*0.+1.,x,y,.5*x*x,x*y,.5*y*y,
                     x**3/6.,.5*x*x*y,.5*x*y*y,y**3/6.),axis=-1)


def matrix():
    p=SITE
    v=np.linalg.pinv(basis(*p.T))
    w=np.zeros((5,10,len(p)))
    for j,a in enumerate(((1,0),(0,1),(2,0),(1,1),(0,2))):
        for k,b in enumerate(((0,0),(1,0),(0,1),(2,0),(1,1),(0,2),
                              (3,0),(2,1),(1,2),(0,3))):
            x,y=np.subtract(b,a)
            if min(x,y)>=0:
                import math
                w[j,k]=p[:,0]**x*p[:,1]**y/(math.factorial(x)*math.factorial(y))
    return np.einsum("ji,djk->dik",v,w)


def kernel(g):
    # Unit-amplitude Gaussian kernel. Derivative covariances are obtained
    # by an exact Cartesian Hermite recurrence. The donor and recipient
    # signs differ whenever an odd derivative acts on the second site.
    p=np.vstack((s.sensor(g,0)[0]+.5,SITE))
    a=np.array(SCALES)[:,None,None,None]
    r=(p[:,None]-p[None])/a
    h=[np.ones_like(r),-r]
    for j in range(1,4):
        h.append(-r*h[-1]-j*h[-2])
    h=np.stack(h,0)
    k=np.exp(-.5*(r*r).sum(-1))
    deriv=[(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)]
    vals=[]
    for x,y in deriv:
        row=[]
        for u,v in deriv:
            row.append(k*h[x+u,...,0]*h[y+v,...,1]*(-1.)**(u+v))
        vals.append(np.stack(row))
    return np.stack(vals)


def moments(h,g):
    lo,hi,_,_,_=n.keys(g,h.device)
    u,v=h[:,lo].double(),h[:,hi].double()
    m=.5*(v+u)
    d=v-u
    return m,d


def packet(q,g):
    _,hi,lo=s.sensor(g,0)
    v,u=q[...,hi].double(),q[...,lo].double()
    return .5*(u+v),v-u


def normalize(x):
    return x/rms(x,(-1,-2))[...,None,None]


def solve(x,y,wt):
    # Columns are standardized over each trajectory. Exposures of
    # different proxy windows are tempered by their resolved amplitude.
    a=x.transpose(-1,-2)
    norm=rms(a,-1)
    z=a/norm[...,None]
    t=y/rms(y,-1)[...,None]
    gram=(z*wt[...,None,:])@z.transpose(-1,-2)/y.size(-1)
    b=(z*wt[...,None,:])@t[...,None]/y.size(-1)
    eye=torch.eye(gram.size(-1),device=y.device,dtype=y.dtype)
    L,good=torch.linalg.cholesky_ex(f.plus(gram)+.035*eye)
    coeff=torch.cholesky_solve(b,L).squeeze(-1)
    w=coeff*rms(y,-1)[...,None]/norm
    res=(a*w[...,None]).sum(-2)-y
    fit=1.-(rms(res)/rms(y)).square()
    return w,fit,res


def regression(m,d,P):
    # Only the 16 locations at each historical *exterior* center supply
    # spatial derivative targets. Center per patch to remove shared drift.
    u=ctr(m[...,81:97])
    v=ctr(d[...,81:97])
    rhs=torch.einsum("...ni,dik->...nkd",u,P)
    x=(rhs-rhs.mean(-2,True)).flatten(-3,-2)
    y=v.flatten(-2)
    wt=torch.ones_like(y)
    vel,score0,_=solve(x[...,:2],y,wt)
    full,score,res=solve(x,y,wt)
    q=rms(res,axis=-1)
    robust,sr,_=solve(x,y,(1.+(res/q[...,None]).square()/4.).reciprocal())
    z=torch.cat((vel,full[...,2:]*0.),-1)
    return torch.stack((z,full,robust),-2),torch.stack((score0,score,sr),-1)


def profiles(m,d,qm,qd):
    return (rms(ctr(m),(-2,-1)),rms(ctr(d),(-2,-1)),rms(ctr(qm)),rms(ctr(qd)))


class Library:
    def __init__(self,g,device):
        self.g=g
        self.device=device
        self.length=tensor(SCALES,device)
        self.nug=tensor(LEVELS,device)
        self.P=tensor(matrix(),device)
        self.K=tensor(kernel(g),device)
        self.A=tensor(difference(33).T,device)
        self.B=tensor(np.eye(16)-1./16.,device)
        self.E=torch.eye(64,device=device,dtype=D)
        self.M=torch.block_diag(self.A,self.A)

    def estimate(self,h):
        mid,d=moments(h,self.g)
        coeff,frac=regression(mid,d,self.P)
        scales=[rms(ctr(t),(-2,-1))for t in (mid,d)]
        return coeff,frac,scales

    def covariance(self,stats):
        a,r,scales=stats
        # A conditionally independent innovation has the same smooth base
        # covariance. Renormalize each field to unit marginal variance.
        scale=torch.stack((self.length,)*2+(self.length**2,)*3,-1)
        w=a[...,None,:]/scale
        K=self.K
        z=torch.einsum("...lx,xlij->...lij",w,K[1:,0])
        v=torch.einsum("...lx,...ly,xylij->...lij",w,w,K[1:,1:])
        var=v[...,0,0].clamp_min(EPS)
        corr=(r.clamp(.01,.997)[...,None]/var).sqrt()
        uk=z*corr[...,None,None]
        dk=v*corr[...,None,None].square()+(1.-r.clamp(.01,.997))[...,None,None,None]*K[0,0]
        # For zero velocity and vanishing power retain independent midpoints.
        dk=torch.where((var>EPS)[...,None,None],dk,K[0,0])
        return uk,dk

    def apply(self,stats,q):
        uk,dk=self.covariance(stats)
        k=self.K[0,0]
        # Create matched interventions using only the phase-sensitive part.
        odd=(uk-uk.transpose(-1,-2))*.5
        even=f.plus(uk)
        cross=torch.stack((uk,even,even-odd,uk*0.),-4)
        field=dk.unsqueeze(-4).expand_as(cross)
        top=k.expand_as(cross)
        a=cross[...,:33,:33]
        b=field[...,:33,:33]
        m=top[...,:33,:33]
        gram=torch.cat((torch.cat((m,a.transpose(-1,-2)),-1),
                        torch.cat((a,b),-1)),-2)
        tgt=torch.cat((cross[...,33:,:33],field[...,33:,:33]),-1)
        v=self.B@field[...,33:,33:]@self.B
        obs=self.M.T@gram@self.M
        obs=obs[...,None,:,:]+self.E*self.nug[:,None,None]
        response=self.B@tgt@self.M
        l,stat=torch.linalg.cholesky_ex(f.plus(obs))
        assert torch.all(stat==0)
        t=response.transpose(-1,-2).unsqueeze(-3).expand(*l.shape[:-1],16)
        P=torch.cholesky_solve(t,l)
        var=v.diagonal(dim1=-2,dim2=-1).mean(-1)[...,None]-(t*P).sum((-1,-2))/16.
        # A single solve for all queries and both exposure choices.
        u,d=packet(q,self.g)
        c=ctr(u)@self.A
        b=ctr(d)@self.A
        sz=rms(c),rms(b)
        us,ds=stats[-1]
        x0=torch.cat((c/us[...,None,None],b/ds[...,None,None]),-1)
        x1=torch.cat((c/sz[0][...,None],b/sz[1][...,None]),-1)
        x=torch.stack((x0,x1),-2)
        mult=torch.stack((ds[...,None].expand_as(sz[1]),sz[1]),-1)
        # Leading dims [record, time, scale, coeff, phase, radius, noise].
        y=torch.einsum("...qmi,...avlnij->...qmavlnj",x,P)
        prediction=y*mult[...,None,None,None,None,None]
        inward=torch.linalg.solve_triangular(l,x1.transpose(-1,-2)[...,None,None,None,None,:,:],upper=False)
        d2=inward.square().sum(-2).transpose(-1,-2).movedim(-2,-5).clamp_min(EPS)
        det=l.diagonal(dim1=-2,dim2=-1).log().sum(-1)*2.
        score=-.5*(det.unsqueeze(-5)+64.*(d2/64.).log())
        total=v.diagonal(dim1=-2,dim2=-1).mean(-1)[...,None]
        return prediction,score,var,total


@lru_cache(None)
def library(g,device):
    return Library(g,device)


def pool(stats,q,book):
    pred,ell,var,total=book.apply(stats,q)
    e=ell.flatten(-2)
    wt=torch.stack(((.72*e).softmax(-1),(.19*e).softmax(-1)),-2)
    out=wt.unsqueeze(-5)@pred.flatten(-3,-2)
    # Response shape [... q, exposure, fit, phase, temperature, cell].
    vr=(var/total.clamp_min(EPS)).clamp_min(0.).flatten(-2)
    err=(vr.unsqueeze(-4).unsqueeze(-2)*wt).sum(-1)
    return out,err,ell.amax((-1,-2))


def review(h,q,g):
    book=library(g,h.device)
    x,y=l.gather(h,g)
    mid,delta=moments(h,g)
    m,d=f.leave(mid),f.leave(delta)
    a,b=regression(m,d,book.P)
    train=a,b,[rms(ctr(v),(-2,-1))for v in (m,d)]
    past=pool(train,x[:,:,0].unflatten(1,(4,5)),book)
    info=book.estimate(h)
    current=pool(info,q,book)
    return tuple(u.flatten(1,2)for u in past),current,info
