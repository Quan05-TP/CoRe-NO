"""Multiscale spectral transfer with fixed spatial marginals.

Learn an oriented marginal spectrum for increments and a second one for
the midpoint. Conditional on the exterior increments the added component
comes only from the part of the measured midpoint not already explained.
Constrain the singular values of the cross-correlation at each band.
"""
import torch,numpy as np
from functools import lru_cache
from . import flow80 as f,cov79 as cv,layout74 as l,shell75 as s,network80 as n
from . import generator81 as gen
from .passage import difference
from .design80 import ctr,rms

D=torch.double
EPS=1.e-60
MODES=("Transfer","Real","Reverse","Independent")
LEVELS=(0.,.0003,.02)
EXPOSURE=("Prior","Local","Joint")
ANGLE=24
W=(.11,.35,.64)
LAM=(.012,.024,.042,.066,.095,.13,.17,.216,.27,.333,.405,.485,.58,.70,.85,1.05,1.35,1.73,2.25,2.95)


def geometry(pts):
    angle=np.pi*np.arange(ANGLE)/ANGLE
    uv=np.stack((np.cos(angle),np.sin(angle)),1)
    freq=np.repeat(LAM,ANGLE)
    k=freq[:,None]*np.tile(uv,(len(LAM),1))
    h=(pts[:,None]-pts[None]).reshape(-1,2)
    proj=k@h.T
    decay=np.exp(-.5*np.square(np.array(W))[:,None,None]*
                  (freq[:,None]**2*np.sum(h*h,-1)))
    return np.tile(k,(len(W),1)),(decay*np.cos(proj)).reshape(-1,len(pts)**2),(
                -decay*np.sin(proj)).reshape(-1,len(pts)**2)


def channels(h,g):
    a,b,c,_,_=n.keys(g,h.device)
    x=h[:,a].double()
    y=h[:,b].double()
    m=ctr(.5*(x+y))
    d=ctr(y-x)
    lag=ctr(x[...,:9]-h[:,c].double())
    return m,d,lag


def probability(L,T=1.):
    return (T*(L-L.amax(-1,True))).softmax(-1)


def priors(k):
    # Approximate oriented annular densities by nonnegative masses of
    # conjugate spectral packets. The radial integration measure is r dr.
    theta=np.arctan2(k[:,1],k[:,0])
    r=np.linalg.norm(k,axis=1)
    width,radius,axis,nug=np.meshgrid(np.array(cv.WIDTH),np.array(cv.RADII),
                             np.arange(len(cv.AXES)),np.array(cv.NOISE),indexing="ij")
    a,t=np.asarray(cv.AXES)[axis.ravel()].T
    d=theta[None]-t[:,None]
    rho=r*np.sqrt(np.cos(d)**2+(a[:,None]*np.sin(d))**2)
    w=width.ravel()[:,None]
    rr=radius.ravel()[:,None]
    pdf=r**2*np.exp(-.5*((rho/rr-1.)/w)**2)
    ax=np.tile(np.repeat(np.log(np.gradient(np.asarray(LAM))/np.asarray(LAM)),ANGLE),len(W))
    basis=np.repeat(np.array(W),len(k)//len(W))
    decor=np.exp(-.5*((np.log(basis/(.83*w/np.sqrt(a[:,None]))))/.64)**2)
    pdf=pdf*decor*np.exp(ax)
    mass=pdf/pdf.sum(1,keepdims=True).clip(min=1.e-300)
    assert np.isfinite(mass).all()and np.max(abs(mass.sum(1)-1.))<1.e-7
    return mass,nug.ravel()


def contract(d):
    return d-d.mean(-1,True)


def norm(x):
    return x.square().mean((-2,-1),True).clamp_min(EPS).sqrt()


def diag(z):
    return z.diagonal(dim1=-2,dim2=-1)


def shell(C,n):
    N=C.size(-1)
    I=torch.eye(N,dtype=D,device=C.device)
    return C+n[...,None,None]*I


def inverse(C):
    L,ok=torch.linalg.cholesky_ex(f.plus(C))
    I=torch.eye(C.size(-1),device=C.device,dtype=D).expand_as(C)
    return torch.cholesky_solve(I,L),ok


def compress(p):
    u,v=p.unbind(-2)
    a=(1.-u.abs().clamp_max(.998).square()).sqrt()
    return torch.stack((u,v.clamp(-a,a)),-2)


class Spectrum:
    def __init__(self,g,device):
        self.g=g
        self.device=device
        pos=cv.offsets(g)[0]
        k,p,r=geometry(pos)
        tensor=lambda x:gen.tensor(x,device)
        self.k=tensor(k)
        self.basis,self.nug=map(tensor,priors(k))
        v=tensor(difference(97).T)
        q=tensor(difference(33).T)
        self.A=q
        self.H=v
        self.B=tensor(np.eye(16)-1./16.)
        idx=np.r_[np.arange(33),np.arange(81,97)]
        def calc(w):
            m=tensor(w).unflatten(-1,(97,97))
            return (v.T@m@v).flatten(-2),m[:,idx][:,:,idx].flatten(-2)
        self.c,self.x=calc(p)
        self.s,self.y=calc(r)
        self.proj=torch.block_diag(q,q)
        self.freq=self.k.square().sum(-1).sqrt()
        self.bank=cv.bank(g,device)

    def mass(self,v):
        # Same three folds and annular scale dictionary for both channels.
        # Use a tempered block score rather than treating repeated points
        # on a single trajectory as independent simulations.
        z,e,q=self.bank.estimate(0,v)
        return e.clamp_min(-145.).unflatten(1,(4,5)).mean(2)

    def prior(self,z):
        v=probability(.43*z+self.bank.prior)
        return v@self.basis,v@self.nug

    def form(self,p,fit=True):
        R,S=(self.c,self.s)if fit else (self.x,self.y)
        n=96 if fit else 49
        a,b,u,v=p.unbind(-2)
        m=(a@R).unflatten(-1,(n,n))
        d=(b@R).unflatten(-1,(n,n))
        c=(u@R+v@S).unflatten(-1,(n,n))
        return m,d,c

    def start(self,h):
        m,d,p=channels(h,self.g)
        return m,d,torch.stack((self.mass(m),self.mass(d)),-2)

    def learn(self,m,d,prior,it):
        # Optimize the complex coherence inside its disk with the
        # increment power constrained to remain near the spatial prior.
        obs=torch.stack((m@self.H,d@self.H),-3)
        size=norm(obs)
        obs=obs/size
        masses,nug=self.prior(prior)
        p0=masses.clamp_min(1.e-12)
        n0=nug.clamp_min(3.e-8)
        a,b=p0.unbind(-2)
        p=torch.stack((a,b,a*0.,b*0.),-2)
        for i in range(it):
            X,Y,Z=self.form(p)
            em,ed=n0.unbind(-1)
            C=torch.cat((torch.cat((shell(X,em),Z.transpose(-1,-2)),-1),
                       torch.cat((Z,shell(Y,ed)),-1)),-2)
            inv,ok=inverse(C)
            u=obs.transpose(-3,-2).flatten(-2)@inv
            G=inv-f.outer(u)
            xx=G[...,:96,:96]
            yy=G[...,96:,96:]
            z=G[...,96:,:96].flatten(-2)
            gr=z@self.c.T
            gi=z@self.s.T
            x=xx.flatten(-2)@self.c.T
            y=yy.flatten(-2)@self.c.T
            l=inv[...,:96,:96].flatten(-2)@self.c.T
            r=inv[...,96:,96:].flatten(-2)@self.c.T
            u,v,t,w=p.unbind(-2)
            # Stable log-power update with a prior at each frequency.
            alpha=.44
            u=(u*(-alpha*x/(l+.18*x.abs()+.1)).clamp(-.75,.65).exp()).clamp(.09*a,14.*a)
            v=(v*(-alpha*y/(r+.18*y.abs()+.1)).clamp(-.75,.65).exp()).clamp(.09*b,14.*b)
            scale=(u*v).sqrt()
            denom=((l*r).clamp_min(.1).sqrt()+.28*(gr.square()+gi.square()).sqrt())
            t=t-.68*scale*gr/denom
            w=w-.68*scale*gi/denom
            shrink=(.985*scale/(t.square()+w.square()+EPS).sqrt()).clamp_max(1.)
            p=torch.stack((u,v,t*shrink,w*shrink),-2)
        assert torch.isfinite(p).all()and torch.all(ok==0)
        return p,n0,size.squeeze(-1).squeeze(-1)

    def response(self,fit,q):
        p,nug,size=fit
        a,b,c,d=p.unbind(-2)
        tag=p.new_tensor([[1.,1.,1.,1.],[1.,1.,1.,0.],[1.,1.,1.,-1.],[1.,1.,0.,0.]])
        X,Y,Z=self.form(p.unsqueeze(-3)*tag[...,None],False)
        # First condition on observed increments alone, then residual
        # midpoint channels. This is also evaluated by a direct block solve.
        scale=p.new_tensor(LEVELS)
        nm,nd=nug.unbind(-1)
        M=self.A
        B=self.B
        a11=shell(M.T@X[...,:33,:33]@M,nm[...,None])
        a22=shell(M.T@Y[...,:33,:33]@M,nd[...,None])
        a21=M.T@Z[...,:33,:33]@M
        a12=a21.transpose(-1,-2)
        c1=B@Z[...,33:,:33]@M
        c2=B@Y[...,33:,:33]@M
        a11=shell(a11.unsqueeze(-3),scale)
        a22=shell(a22.unsqueeze(-3),scale)
        a12=a12.unsqueeze(-3)
        a21=a21.unsqueeze(-3)
        c1=c1.unsqueeze(-3)
        c2=c2.unsqueeze(-3)
        inv,ok=inverse(a22)
        filt=c2@inv
        operator=a12@inv
        cov=a11-operator@a21
        K=(c1-filt@a21)
        inv,ok2=inverse(cov)
        coef=K@inv
        var=diag(B@Y[...,33:,33:]@B).mean(-1)[...,None]-(c2*filt).sum((-1,-2))/16.
        gain=(K*coef).sum((-1,-2))/16.
        assert torch.all(ok==0)and torch.all(ok2==0)
        mid,inc=gen.packet(q,self.g)
        zm,zd=ctr(mid)@M,ctr(inc)@M
        exposure=size[...,1:]/size[...,0:1]
        cur=rms(zd)/rms(zm)
        x0=zm*exposure[...,None]
        x1=zm*cur[...,None]
        x2=zm*(exposure*(cur/exposure).clamp(.25,4.).sqrt())[...,None]
        mid=torch.stack((x0,x1,x2),-2)
        prov=torch.einsum("...qk,...vrjk->...qvrj",zd,operator)
        aux=torch.einsum("...qk,...vrjk->...qvrj",zd,filt)
        resid=mid[...,None,None,:]-prov.unsqueeze(-4)
        shift=torch.einsum("...qivrk,...vrjk->...qivrj",resid,coef)
        z=aux.unsqueeze(-4)+shift
        value=z*torch.minimum(torch.ones_like(rms(z)),1.42*rms(zd)[...,None,None,None]/rms(z))[...,None]
        # Conditional likelihood of the midpoint given the change. A
        # large residual here is direct evidence against transfer.
        cost=torch.einsum("...qivrk,...vrjk,...qivrj->...qivr",resid,inv,resid)/32.
        det=torch.linalg.slogdet(cov)[1]/32.
        relative=cost/rms(zd).square()[...,None,None,None]
        sharp=relative.clamp_min(EPS).log()+det.unsqueeze(-3).unsqueeze(-4)
        body=torch.stack((var,gain,det),-1)
        signal=(d.square()/a.clamp_min(EPS)).sum(-1)/b.sum(-1)
        even=(c.square()/a.clamp_min(EPS)).sum(-1)/b.sum(-1)
        return value,sharp,body,torch.stack((signal,even),-1)


@lru_cache(None)
def library(g,device):return Spectrum(g,device)


def apply(h,q,g,steps=12):
    model=library(g,h.device)
    m,d,pri=model.start(h)
    x,y=l.gather(h,g)
    val=(pri.sum(1,True)-pri)/3.
    train=model.learn(f.leave(m),f.leave(d),val,steps)
    past=model.response(train,x[:,:,0].unflatten(1,(4,5)))
    fit=model.learn(m,d,pri.mean(1),steps)
    current=model.response(fit,q)
    return (*[a.flatten(1,2)for a in past[:2]],*past[2:]),current,fit
