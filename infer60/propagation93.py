"""Estimate a signed discrete generator from external space-time moments.

A Hermitian midpoint/increment law is fitted in a nonuniform Fourier
basis. Estimate phase in both one- and five-step blocks. Project signed
one-step estimates on a low-dimensional propagation family, and use
multi-step consistency to interpolate the phase estimate. At each query
the prediction of the change is conditional on the paid readings only.
"""
from functools import lru_cache
import numpy as np
import torch
from . import cov79 as cv,layout74 as l,generator81 as gen
from . import flow80 as f
from .passage import difference
from .design80 import ctr,rms

D=torch.double
EPS=1.e-40
INTERVENTIONS=("Forward","Backward","Standing")
FORMS=("Flexible","Speed","Dispersion","Joint","Cycle","Long","Radial","Current")
FREQ=(.019,.034,.054,.079,.107,.139,.175,.215,.261,.313,.371,.435,.505,
      .584,.672,.771,.882,1.006,1.16,1.35,1.60,1.96,2.46,3.05)
N_ANGLE=32
LIGHT=(.0000001,.000075,.009)
NAMES=tuple(a+"_"+b for a in FORMS for b in INTERVENTIONS)
FEATURES=("axis0","axis1","speed","cubic0","cubic1","cubic","agreement",
          "persistent","phase","power","one","five","kernel","noise","resolved",
          "weight","confidence","ratio","cadence","cycle")


def transpose(z):return z.transpose(-1,-2)


def ice(a):
    m=a.size(-1)
    I=torch.eye(m,device=a.device,dtype=D)
    L,err=torch.linalg.cholesky_ex(f.plus(a))
    assert (err==0).all()
    return torch.cholesky_solve(I.expand_as(L),L)


def grid():
    phi=np.pi*np.arange(N_ANGLE)/N_ANGLE
    d=np.stack((np.cos(phi),np.sin(phi)),-1)
    k=(np.asarray(FREQ)[:,None,None]*d[None]).reshape(-1,2)
    # Spectral trapezoids with an elliptical radial prior fitted by a
    # separate likelihood using exact angular integration.
    r=np.linalg.norm(k,axis=1)
    dirs=np.asarray(cv.AXES)
    width,peak,axis,noise=np.meshgrid(np.asarray(cv.WIDTH),np.asarray(cv.RADII),
                    np.arange(len(dirs)),np.asarray(cv.NOISE),indexing="ij")
    stretch,heading=dirs[axis.reshape(-1)].T
    theta=np.arctan2(k[:,1],k[:,0])
    ang=theta[None]-heading[:,None]
    radius=r[None]*np.hypot(np.cos(ang),np.sin(ang)*stretch[:,None])
    step=np.repeat(np.gradient(np.asarray(FREQ)),N_ANGLE)
    mass=r[None]*step[None]*np.exp(-.5*((radius/peak.reshape(-1,1)-1.)/width.reshape(-1,1))**2)
    mass/=mass.sum(1,keepdims=True).clip(min=1.e-100)
    return k,mass,noise.ravel()


def clean(a):return a/a.square().mean((-2,-1),True).clamp_min(EPS).sqrt()


def mx(x):return x.square().mean((-2,-1)).clamp_min(EPS).sqrt()


def lag(a,n):
    z=a.unflatten(-2,(-1,5))
    t=z[...,:-n,:]
    u=z[...,n:,:]
    num=(t*u.conj()).flatten(-3,-2).mean(-2)
    den=(t.abs().square()+u.abs().square()).flatten(-3,-2).mean(-2)
    return 2.*num/den.clamp_min(EPS)


def dot(x,y):return (x*y).sum(-1)


class Bank:
    def __init__(self,g,device):
        self.g=g
        self.bank=cv.bank(g,device)
        t=lambda x:gen.tensor(x,device)
        self.k,self.mass,self.nug=map(t,grid())
        self.r=self.k.norm(dim=-1)
        pts=t(cv.offsets(g)[0])
        hist=t(difference(97).T)
        qr=t(difference(33).T)
        out=t(np.eye(16)-1./16.)
        self.h=hist
        self.q=qr
        phase=pts@self.k.T
        # Quadrature atoms for observations and to-be-reconstructed changes.
        self.V=torch.complex(phase.cos(),phase.sin())
        self.U=transpose(hist).to(self.V)@self.V
        self.U0=torch.cat((self.U.real,self.U.imag),0)
        self.Q=transpose(qr).to(self.V)@self.V[:33]
        self.Y=out.to(self.V)@self.V[81:]
        A=self.Q
        B=self.Y
        obs=A[:,None,:]*A[None,:,:].conj()
        hidden=B[:,None,:]*A[None,:,:].conj()
        uf=self.U
        self.gram=(uf[:,None,:]*uf[None,:,:].conj()).real.flatten(0,1).contiguous().T
        self.cos=obs.real.flatten(0,1).contiguous().T
        self.sin=-obs.imag.flatten(0,1).contiguous().T
        self.tcos=hidden.real.flatten(0,1).contiguous().T
        self.tsin=-hidden.imag.flatten(0,1).contiguous().T
        self.ridge=t(LIGHT)
        self.I=torch.eye(32,dtype=D,device=device)
        self.H=torch.eye(96,dtype=D,device=device)

    def spectrum(self,vals):
        ll=self.bank.estimate(0,vals)[1].clamp_min(-160.).mean(-2)
        weight=(.60*ll+self.bank.prior).softmax(-1)
        mass=weight@self.mass
        nug=(weight@self.nug).clamp_min(2.e-7)
        return mass,nug

    def expand(self,z,mass,noise):
        cov=(mass@self.gram).unflatten(-1,(96,96))
        inv=ice(cov+noise[...,None,None]*self.H)
        matrix=inv@self.U0[:96]
        imag=inv@self.U0[96:]
        x=ctr(z)@self.h
        v=torch.complex(x@matrix,-(x@imag))
        leverage=((matrix*self.U0[:96]).sum(-2)+(imag*self.U0[96:]).sum(-2))
        signal=(leverage*mass).clamp(0.,1.)
        # Estimate the mode amplitude in the original measurement units.
        return v*mass.unsqueeze(-2),signal

    def locate(self,h):
        mid,inc=gen.moments(h,self.g)
        return self.measure(ctr(mid),ctr(inc))

    def measure(self,mid,inc):
        a,na=self.spectrum(mid)
        b,nb=self.spectrum(inc)
        A,x=self.expand(mid,a,na)
        B,y=self.expand(inc,b,nb)
        p=A.abs().square().mean(-2)
        q=B.abs().square().mean(-2)
        cross=(B*A.conj()).mean(-2)
        signed=cross.imag/(p*q).sqrt().clamp_min(EPS)
        # For exp(i k.x - i w t), increment/midpoint = -2i tan(w/2).
        # Agreement at lag 5 provides a separate check on the phase.
        ratio=(q/(p+1.e-6*p.mean(-1,True)).clamp_min(EPS)).sqrt()
        omega=2.*torch.atan(-.5*signed*ratio)
        long=lag(A,1)
        longer=lag(A,2)
        response=lag(B,1)
        z=long.imag
        amp=long.abs()
        check=(long*torch.exp(-5j*omega)).real
        cancel=longer-long.square()
        support=(a*b).sqrt()*((x*y).clamp_min(0.)+.001).sqrt()
        wt=support/support.sum(-1,True).clamp_min(EPS)
        # Frequencies that have marginal support in the historical
        # experiment but little measured phase coherence stay uncertain.
        importance=wt*(.22+.78*signed.abs())
        denom=importance.sum(-1,True).clamp_min(EPS)
        w=importance/denom
        scale=(wt*self.r.square()).sum(-1,True).clamp_min(.001).sqrt()
        K=self.k/scale[...,None]
        F=K*(self.r/scale).square()[...,None]
        def fit(P,lam):
            Z=transpose(P)*w[...,None,:]
            gram=Z@P
            u=torch.eye(P.size(-1),device=mid.device,dtype=D)
            rhs=Z@omega[...,None]
            m=ice(gram+lam*u)@rhs
            est=(P@m)[...,0]
            return est,m[...,0]
        speed,velocity=fit(K,.004)
        cubic,vector=fit(F,.004)
        mixture,v=fit(torch.cat((K,F),-1),.009)
        v1=velocity/scale
        v3=vector/scale.pow(3)
        sign0=torch.tanh(-signed*2.3)
        fine=omega+torch.sin(torch.angle(long)-5.*omega)*amp*.17
        selector=torch.stack((omega,speed,cubic,mixture,fine),-2)
        # For the wave branch, allow opposite propagation across a line
        # in angle without imposing an axis on the other alternatives.
        phi=self.k[:,0]
        line=torch.where(phi.abs()<1.e-8,self.k[:,1],phi).sign()
        ang=dot(w,omega*line*self.r)/dot(w,self.r.square()).clamp_min(.001)
        radial=ang[...,None]*line*self.r
        # Pick the local sheet of the fifth root using the short-lag fit.
        unwrap=omega+torch.angle(long*torch.exp(-5j*omega))*.2
        selector=torch.cat((selector,unwrap.unsqueeze(-2),radial.unsqueeze(-2),omega.unsqueeze(-2)),-2)
        strength=(dot(w,signed.square())+.07).sqrt().clamp(0.,.999)
        co=torch.sin(selector*.5)
        phase=-(co/(co.abs()+.055))*strength[...,None,None]
        phase[...,0,:]=signed*.98
        phase[...,4,:]=.5*phase[...,4,:]+.5*signed
        phase[...,5,:]*=amp.sqrt()
        phase[...,7,:]=signed*.98
        phase=phase.clamp(-.998,.998)
        # Historical displacement versus transfer checks.
        r=dot(w,check)
        valid=dot(w,amp)
        cad=dot(w,(long*response.conj()).real)
        score=dot(w,cancel.abs())
        supported=dot(w,(x*y).sqrt())
        meta=torch.stack((v1[...,0],v1[...,1],v1.norm(dim=-1),v3[...,0],v3[...,1],
              v3.norm(dim=-1),r,valid,dot(w,signed.abs()),dot(w,ratio),
              dot(w,omega.abs()),dot(w,z.abs()),scale[...,0],nb,supported,strength,
              dot(w,sign0*z),mx(inc)/mx(mid),cad,score),-1)
        return a,b,na,nb,phase,selector,meta

    def predict(self,fit,q):
        a,b,na,nb,phase,omega,meta=fit
        mid,inc=gen.packet(q,self.g)
        xm=ctr(mid)@self.q
        xd=ctr(inc)@self.q
        # Blend channel powers with the prior implied by a travelling
        # dispersion relation. Hold the resulting marginals identical in
        # forward, reversed and standing calculations.
        x=(omega*.5).tan().clamp(-5.,5.).square()
        dy=a[...,None,:]*x
        new=(dy+.001*b[...,None,:])/(dy.sum(-1,True)+.001)
        gate=(phase.square().mean(-1)*.31+.53)[...,None]
        gate[...,[0,4,5,7],:]=0.
        mass=b.unsqueeze(-2)+gate*(new-b.unsqueeze(-2))
        cross=(mass*a.unsqueeze(-2)).clamp_min(0.).sqrt()*phase
        # [record,...,form,contrast,contrast]
        def matrix(x,A,sz):return (x@A).unflatten(-1,(sz,32))
        lev=matrix(a,self.cos,32)
        d=matrix(mass,self.cos,32)
        z=matrix(cross,self.sin,32)
        C=matrix(mass,self.tcos,16)
        Z=matrix(cross,self.tsin,16)
        # Schur-complement the spatial prediction from both score and
        # readout. Opposite signs share the same conditional covariance.
        nd=d.unsqueeze(-3)+(nb[...,None,None]+self.ridge)[...,None,None]*self.I
        di=ice(nd)
        m=lev[...,None,None,:,:]+(na[...,None,None]+self.ridge)[...,None,None]*self.I
        F=C.unsqueeze(-3)@di
        G=transpose(z).unsqueeze(-3)@di
        H=m-G@z.unsqueeze(-3)
        hi=ice(H)
        E=(Z.unsqueeze(-3)-F@z.unsqueeze(-3))@hi
        proj=lambda w,u:torch.einsum("...frih,...th->...tfri",w,u)
        baseline=proj(F,xd)
        stim=proj(E,xm)
        induced=proj(E@G,xd)
        # Query-only scale transfer is one deliberately separate form.
        # The other estimates blend past and measured exposure.
        power=rms(xd)/rms(xm)
        pivot=meta[...,17:18]
        adjust=power/pivot.clamp_min(EPS)
        factor=power[...,None]*adjust.clamp(.18,6.).pow(-.48)[...,None]
        factor=factor.expand(*power.shape,len(FORMS)).clone()
        factor[...,-1]=power
        direct=stim*factor[...,None,None]
        centered=baseline-induced
        out=torch.stack((centered+direct,centered-direct,baseline),-3)
        # Score the nugget levels with the same marginal increment law.
        loss=(proj(di,xd)*xd[...,None,None,:]).mean(-1).clamp_min(EPS)
        penalty=torch.linalg.slogdet(nd)[1].unsqueeze(-3)/32.
        prob=(-8.*(loss.log()+penalty)).softmax(-1)
        est=(out*prob[...,None,:,None]).sum(-2)
        size=rms(ctr(inc))
        est=ctr(est.flatten(-3,-2))
        est=est*(1.5*size[...,None]/rms(est)).clamp_max(1.)[...,None]
        assert torch.isfinite(est).all()
        return est


@lru_cache(None)
def bank(g,device):return Bank(g,device)


def read(h,q,g):
    k=bank(g,h.device)
    x,y=l.gather(h,g)
    m,d=gen.moments(h,g)
    hold=k.measure(f.leave(ctr(m)),f.leave(ctr(d)))
    z=k.predict(hold,x[:,:,0].unflatten(1,(4,5))).flatten(1,2)
    full=k.measure(ctr(m),ctr(d))
    now=k.predict(full,q)
    pred=torch.cat((z,now),1)
    assert pred.shape==(len(h),20+q.size(1),len(NAMES),16)
    assert full[-1].shape==(len(h),len(FEATURES)) and full[-1].isfinite().all()
    return pred,full[-1]
