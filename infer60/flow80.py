"""Estimate a spatially resolved transfer between midpoint and increment.

With character exp(+i k.x), a lag gain T gives a midpoint-to-change
response 2(T-I)/(T+I). We recover a distribution over this complex
response, not a particular PDE. A 2 by 2 complex spectrum per packet
includes travelling, standing and attenuating modes. Training uses no
current packet values and no other case.
"""
from functools import lru_cache
import numpy as np
import torch
from . import network80 as net,layout74 as l,cov79 as cv,shell75 as s
from .passage import difference

D=torch.double
EPS=1.e-64
RAD=(.018,.032,.048,.072,.104,.146,.199,.266,.345,.445,.56,.715,.915,1.18,1.55,2.05,2.74)
ANGLE=12
WIDTH=(.23,.60)
NUGGET=(3.e-7,3.e-4,.025)
STEPS=10


def atoms(pts):
    # The Fourier transform of each Gaussian is nonnegative. The phase
    # conjugate at -k is implicit in the real-valued covariance.
    angle=np.pi*np.arange(ANGLE)/ANGLE
    uv=np.stack((np.cos(angle),np.sin(angle)),1)
    k=(np.array(RAD)[:,None,None]*uv[None]).reshape(-1,2)
    dist=pts[:,None]-pts[None]
    proj=k@dist.reshape(-1,2).T
    r2=np.sum(dist*dist,-1).ravel()[None]*np.sum(k*k,-1,keepdims=True)
    decay=np.exp(-.5*np.square(np.array(WIDTH))[:,None,None]*r2)
    return np.tile(k,(len(WIDTH),1)),(decay*np.cos(proj)).reshape(-1,len(pts)**2),(
                     -decay*np.sin(proj)).reshape(-1,len(pts)**2)


def contract(x):
    return x-x.mean(-1,True)


def scatter(x):
    a=x.square().mean((-2,-1),True).clamp_min(EPS).sqrt()
    return x/a,a


def getxy(h,g):
    lo,hi,_,_,_=net.keys(g,h.device)
    a=h[:,lo].double()
    b=h[:,hi].double()
    return contract(a*.5+b*.5),contract(b-a)


def observe(q,g):
    _,_,_,lo,hi=net.keys(g,q.device)
    a=q[...,lo].double()
    b=q[...,hi].double()
    return contract(a*.5+b*.5),contract(b-a)


def shear(a,b,c,d):
    # Orthogonal projection into the cone of positive Hermitian spectra.
    a,b=a.clamp_min(EPS),b.clamp_min(EPS)
    r=(c.square()+d.square()).clamp_min(EPS)
    f=(.9995*(a*b/r).sqrt()).clamp_max(1.)
    return torch.stack((a,b,c*f,d*f),-2)


def root(a,b,c,d):
    t=(a*b-c*c-d*d).clamp_min(EPS).sqrt()
    w=(a+b+2.*t).clamp_min(EPS).rsqrt()
    return (a+t)*w,(b+t)*w,c*w,d*w


def sandwich(left,right):
    # Hermitian L R L without complex BLAS, ordered 00,11,Re10,Im10.
    a,b,c,d=left
    x,y,u,v=right
    z=c*c+d*d
    t=2.*(c*u+d*v)
    g=a*x+b*y+t
    det=a*b-z
    return a*a*x+z*y+a*t,b*b*y+z*x+b*t,c*g+det*u,d*g+det*v


def ratio(a,b):
    return a/b.clamp_min(EPS)


def plus(x):
    return (x+x.transpose(-1,-2))*.5


def outer(x):
    return x.transpose(-1,-2)@x/x.size(-2)


def diag2(a,b):
    return torch.cat((torch.cat((a,torch.zeros_like(a)),-1),
                      torch.cat((torch.zeros_like(b),b),-1)),-2)


class Field:
    def __init__(self,g,device):
        self.g=g
        self.device=device
        pts,sites,_,_=cv.offsets(g)
        assert np.array_equal(sites[0],np.arange(33))
        assert np.array_equal(pts[81:],l.CORE)
        k,p,r=atoms(pts)
        self.count=len(k)
        def value(x):
            return torch.tensor(np.ascontiguousarray(x),device=device,dtype=D)
        self.k=value(k)
        self.atoms=value(np.stack((p,r)))
        N=len(pts)
        self.n=N-1
        self.proj=value(difference(N).T)
        self.e=torch.eye(self.n,device=device,dtype=D)
        self.sub=value(difference(33).T)
        self.a=torch.block_diag(self.sub,self.sub)
        self.b=value(np.eye(16)-1./16.)
        def comp(x):
            return (self.proj.T@x.view(len(k),N,N)@self.proj).flatten(1)
        self.cos,self.sin=[comp(u)for u in self.atoms]
        # Dense-only columns for current inference. Use all 97 historical
        # sites, including historical labels which are exterior readings.
        idx=np.r_[np.arange(33),np.arange(81,97)]
        self.re,self.im=[u.view(-1,N,N)[:,idx][:,:,idx].flatten(1)
                         for u in self.atoms]
        self.mass=value(np.tile(np.repeat(1./np.sqrt(np.array(RAD)),ANGLE),len(WIDTH)))
        self.mass=self.mass/self.mass.sum()

    def matrix(self,p,fit=True):
        s0,s1,e,o=p.unbind(-2)
        a,b=(self.cos,self.sin)if fit else (self.re,self.im)
        n=self.n if fit else 49
        cov=(p[...,:3,:]@a).unflatten(-1,(n,n))
        cross=cov[...,2,:,:]+(o@b).unflatten(-1,(n,n))
        l,r=cov[...,0,:,:],cov[...,1,:,:]
        return torch.cat((torch.cat((l,cross.transpose(-1,-2)),-1),
                          torch.cat((cross,r),-1)),-2)

    def adjoint(self,x):
        n=self.n
        k=x[...,:n,:n]
        m=x[...,n:,n:]
        cross=x[...,n:,:n]
        p=torch.stack((k,m,cross),-3).flatten(-2)@self.cos.T
        return (*p.unbind(-2),cross.flatten(-2)@self.sin.T)

    def learn(self,first,second,it=STEPS,tie=False):
        m,um=scatter(first@self.proj)
        d,ud=scatter(second@self.proj)
        y=torch.cat((m,d),-1)
        n=self.n
        init=self.mass.expand(*y.shape[:-2],-1)
        p=torch.stack((init,init,init*0.,init*0.),-2)
        noise=y.new_full((*y.shape[:-2],2),.002)
        for _ in range(it):
            nug=torch.diag_embed(noise.repeat_interleave(n,-1))
            model=self.matrix(p)+nug
            L,info=torch.linalg.cholesky_ex(plus(model))
            # Refit the spectral covariance via a normalized Fisher score.
            eye=torch.eye(2*n,device=p.device,dtype=D).expand_as(L)
            inv=torch.cholesky_solve(eye,L)
            data=outer(y@inv)
            A=self.adjoint(inv)
            B=self.adjoint(data)
            # A and B are Gram matrices. Congruence by sqrt(S) allows
            # relative updates and respects the phase of the cross term.
            r=root(*p.unbind(-2))
            a,b,c,d0=sandwich(r,A)
            x,z,u,v=sandwich(r,B)
            ridge=.002
            # PSD-preserving, normalized exponent-free gradient step.
            # Update S by S(B-A)S scaled by joint leverage. The eigenvalues
            # of sqrt(S) A sqrt(S) are bounded by its trace.
            amp=(a+b+.10*(x+z)+ridge).reciprocal()*.94
            da,db,dc,dd=sandwich(r,((x-a)*amp,(z-b)*amp,(u-c)*amp,(v-d0)*amp))
            q0,q1,q2,q3=p.unbind(-2)
            p=shear(q0+da,q1+db,q2+dc,q3+dd)
            if tie:p=p*torch.tensor([1.,1.,1.,0.],device=p.device)[:,None]
            # Update the two unresolved noise powers.
            def trace(x):
                return x.diagonal(dim1=-1,dim2=-2).unflatten(-1,(2,n)).sum(-1)
            noise=(noise*(trace(data)/trace(inv).clamp_min(EPS)).clamp(.02,25.).sqrt()
                   ).clamp(1.e-8,.35)
        return p,noise,um,ud

    def apply(self,fit,q,sym=False):
        p,noise,um,ud=fit
        m,d=observe(q,self.g)
        # Contrast-based Gaussian conditioning. Current amplitude may
        # have changed. Evaluate empirical and local scales separately.
        mid=m@self.sub
        inc=d@self.sub
        A=mid.square().mean(-1,True).clamp_min(EPS).sqrt()
        B=inc.square().mean(-1,True).clamp_min(EPS).sqrt()
        cur=torch.cat((mid/um,inc/ud),-1)
        local=torch.cat((mid/A,inc/B),-1)
        now=torch.stack((cur,local),-2)
        # Collect signed time direction, no orientation, reverse time
        # and independent mid and change controls with identical work.
        tag=p.new_tensor([[1,1,1,1],[1,1,1,0],[1,1,1,-1],[1,1,0,0]])
        u=p[...,None,:,:]*tag[:,:,None]
        cov=self.matrix(u,False)
        j=torch.cat((torch.arange(33,device=p.device),
                     49+torch.arange(33,device=p.device)))
        obs=cov.index_select(-2,j).index_select(-1,j)
        obs=self.a.T@obs@self.a
        dest=self.b@cov[...,-16:,:].index_select(-1,j)@self.a
        tgt=self.b@cov[...,-16:,-16:]@self.b
        nug=noise.repeat_interleave(32,-1)
        levels=p.new_tensor((0.,.001,.035))
        C=obs[...,None,:,:]+torch.diag_embed(nug[...,None,None,:]+levels[:,None])
        L,info=torch.linalg.cholesky_ex(plus(C))
        t=dest[...,None,:,:].transpose(-1,-2).expand(*L.shape[:-1],16)
        coeff=torch.cholesky_solve(t,L)
        var=(tgt[...,None,:,:]-dest[...,None,:,:]@coeff).diagonal(dim1=-2,dim2=-1).mean(-1)
        pred=torch.einsum("...tmj,...vcjk->...tvmck",now,coeff)
        scaling=torch.stack((ud.expand_as(B),B),-2)
        pred=pred*scaling.unsqueeze(-3).unsqueeze(-2)
        return pred,var

    def checks(self,fit):
        p,noise,um,ud=fit
        a,b,c,d=p.unbind(-2)
        # Fitted complex response of change to midpoint. Convert the
        # fitted first moment to an effective velocity by regression.
        G=(a[...,None]*self.k).transpose(-1,-2)@self.k
        rhs=(d@self.k)*(ud/um).squeeze(-1)
        reg=.0005*G.diagonal(dim1=-2,dim2=-1).sum(-1)
        I=torch.eye(2,device=p.device,dtype=D)
        velocity=-torch.linalg.solve_ex(G+reg[...,None,None]*I,rhs[...,None])[0].squeeze(-1)
        signed=(d.square()/a.clamp_min(EPS)).sum(-1)/b.sum(-1).clamp_min(EPS)
        coh=((d.square()+c.square())/a.clamp_min(EPS)).sum(-1)/b.sum(-1).clamp_min(EPS)
        return torch.cat((velocity,noise,coh[...,None],signed[...,None]),-1)


@lru_cache(None)
def bank(g,device):
    return Field(g,device)


def leave(values):
    # Fit on three corners and predict the fourth. Also fit on the whole
    # history for the actual query, with equal weight per observation.
    x=values.unflatten(1,(4,5))
    return torch.stack([torch.cat((x[:,:i],x[:,i+1:]),1).flatten(1,2)
                        for i in range(4)],1)


def crossfit(h,q,g,it=STEPS):
    law=bank(g,h.device)
    m,d=getxy(h,g)
    x,y=l.gather(h,g)
    z=x[:,:,0].unflatten(1,(4,5))
    train=law.learn(leave(m),leave(d),it)
    old=law.apply(train,z)[0].flatten(1,2)
    fit=law.learn(m,d,it)
    out,var=law.apply(fit,q)
    return out,old,law.checks(fit),var
