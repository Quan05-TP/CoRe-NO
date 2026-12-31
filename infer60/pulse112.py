"""Identify mixtures of oscillatory dispersion laws from repeated exterior packets.

The field has unknown level in each channel. In the spectral model the
phase of the discrete second difference is tied to the last two levels.
At the same spatial frequency signed rates are in quadrature with the
midpoint. Marginal phase velocity, band width and coherence are unknown.
"""
import numpy as np,torch
from scipy.special import j0
from functools import lru_cache
from .passage import difference,factor
from . import generator81 as gen,cov79 as cv, layout74 as l
from .design80 import ctr,rms
D=torch.double
EPS=1.e-62
FREQ=(.024,.039,.061,.091,.125,.170,.22,.28,.355,.45,.56,.70,.88,1.1,1.38,1.78,2.28)
VELOCITY=(.04,.17,.42,.8,1.35,2.,2.8,3.8,5.2,7.,10.,16.,26.)
WIDTH=(.09,.32,.60,1.)
ORDER=(0.,1.,2.)
NOISE=(.000006,.01,.15)
NAMES=("Resonance","NoPast","Pool","ScaleFree","One","Uniform","Elastic",
         "NoAcceleration","NoRate","Reverse","Static","Phase","Shift","Quadratic",
         "Narrow","Wide","Current","Delayed","Forecast","Tempered")
INFO=("rate","width","wave","mass","noise","spectrum","confidence","change",
      "mismatch","moment","cross","speed","angular","covered","stability","constant")


def family():
    # order zero is a common oscillation, one a wave and two dispersive.
    rate,spread,n,p,c=np.meshgrid(FREQ,WIDTH,NOISE,ORDER,VELOCITY,indexing="ij")
    a=np.stack([v.ravel()for v in (rate,spread,n,p,c)],-1)
    phase=a[:,0]*a[:,4]
    return a[(phase<=2.9)&(phase>=.0007)]


def matrices(g):
    pts=cv.offsets(g)[0].astype("d")+.5
    loc=np.vstack((pts[:33],pts[81:]))
    r=np.linalg.norm(loc[:,None]-loc[None],axis=-1)
    radii,rev=np.unique(r.ravel(),return_inverse=True)
    basis=np.zeros((48,49))
    basis[:32,:33]=difference(33)
    basis[32:,33:]=np.eye(16)-1./16.
    a=difference(9)
    # Accelerations use nine of the same 33 sensing points. This basis
    # maps normalized sensor coordinates to eight observed contrasts.
    U=a@basis[:32,:9].T
    q=np.linspace(-3.65,3.65,37)
    book={}
    for k in FREQ:
        for w in WIDTH:
            rs=(1.+q*w).clip(min=.01)
            mass=rs*np.exp(-.5*q*q)
            mass/=mass.sum()
            phi=j0((k*rs)[:,None]*radii)
            b=basis@phi[:,rev.ravel()].reshape(-1,49,49)@basis.T
            book[k,w]=(rs,mass,b)
    return book,U


def covariances(g):
    params=family()
    book,U=matrices(g)
    for start in range(0,len(params),112):
        ps=params[start:start+112]
        value=[]
        for k,w,n,p,c in ps:
            r,mass,b=book[k,w]
            phase=k*c*(r**p)
            # For a Fourier component, M=(u[0]+u[-1])/2, D=u[0]-u[-1],
            # A=D-(u[-1]-u[-2]) = (1-cos(omega))*(D-2M).
            z=1.-np.cos(phase)
            m=1.-.5*z
            d=2.*z
            # Normalize marginal channels for conditioning, restoring their
            # relative units in the likelihood and readout below.
            coeff=np.stack((m,d,4.*z*z,-2.*m*z,d*z))
            norm=np.sqrt((coeff[:3]@mass).clip(1.e-20))
            denom=np.concatenate((norm**2,[norm[0]*norm[2],norm[1]*norm[2]]))
            blocks=(coeff/denom[:,None]*mass)@b.reshape(len(b),-1)
            M,V,A,C,H=blocks.reshape(5,48,48)
            # Preserve marginal contrast energy under frequency-independent
            # sensor/model noise. Do not add this nugget to the target.
            G=np.zeros((88,88))
            ix=np.r_[32:64,72:88]
            G[:32,:32]=M[:32,:32]
            G[np.ix_(ix,ix)]=V
            G[64:72,64:72]=U@A[:32,:32]@U.T
            G[:32,64:72]=C[:32,:32]@U.T
            G[64:72,:32]=G[:32,64:72].T
            G[ix,64:72]=H[:,:32]@U.T
            G[64:72,ix]=G[ix,64:72].T
            G[np.arange(72),np.arange(72)]+=n
            value.append((G,norm))
        W,S=map(np.stack,zip(*value))
        yield ps,W,S


def build(g):
    records=[]
    for ps,G,S in covariances(g):
        W,ld,F,Q=factor(G,72)
        # Without acceleration the midpoint has no odd directional
        # cross moment with the increment for this pair-symmetric prior.
        V=G[:,32:64,32:64]
        vf=np.linalg.inv(V)
        direct=G[:,72:,32:64]@vf
        vm=np.linalg.inv(G[:,:32,:32])
        ld0=np.linalg.slogdet(G[:,:32,:32])[1]+np.linalg.slogdet(V)[1]
        trace=lambda A:np.trace(A,axis1=1,axis2=2)/16.
        records.append((ps,S,W.transpose(0,2,1)@W,ld,F,trace(Q),trace(G[:,72:,72:]),
              direct,vm,vf,ld0))
    return [np.concatenate(t)for t in zip(*records)]


def regime(h,q,g):
    # Acceleration, time-lag correlation, scale ratio and shift are
    # observable. Use distinct normalization at every corner and time.
    support,_=l.gather(h,g)
    packet=torch.cat((support[:,:,0],q),1)
    m,d=gen.packet(packet,g)
    earlier=ctr(packet[...,9:18].double()-packet[...,:9].double())
    a=ctr(d[...,:9])-earlier
    vx=ctr(d[...,:9])
    lag=(vx*earlier).mean(-1)/(rms(vx)*rms(earlier))
    m,d=ctr(m),ctr(d)
    md=(m*d).mean(-1)/(rms(m)*rms(d))
    return m,d,a,lag,md


class Bank:
    def __init__(self,g,device):
        self.g=g
        self.device=device
        pack=build(g)
        ps,S,P,ld,F,var,total,direct,vm,vf,ld0=pack
        self.size=len(ps)
        def tensor(x):return torch.tensor(np.ascontiguousarray(x),device=device,dtype=D)
        self.W=tensor(difference(33).T)
        self.J=tensor(difference(9).T)
        self.rate,self.width,self.n,self.p,self.c=tensor(ps.T).unbind(0)
        self.det=tensor(ld)
        self.det0=tensor(ld0)
        self.var=tensor(var)
        self.total=tensor(total)
        self.sm,self.sd,self.sa=tensor(S.T).unbind(0)
        self.m=self.sd/self.sm
        self.a=self.sd/self.sa
        self.prior=-.25*(self.p!=1.).double()-.55*(self.n<.00001).double()
        self.prior=self.prior-.3*(self.width<.12).double()-.3*(self.rate<.06).double()
        self.prior=self.prior-.28*(self.c>8.).double()
        mat=lambda u:tensor(u.reshape(self.size,-1).T)
        def weights(y):return tensor(y.transpose(2,0,1).reshape(y.shape[-1],-1))
        self.MM=mat(P[:,:32,:32])
        self.DD=mat(P[:,32:64,32:64])
        self.AA=mat(P[:,64:,64:])
        self.MD=mat(P[:,:32,32:64])
        self.MA=mat(P[:,:32,64:])
        self.DA=mat(P[:,32:64,64:])
        self.M0=mat(vm)
        self.D0=mat(vf)
        self.WM,self.WD,self.WA=map(weights,(F[:,:,:32],F[:,:,32:64],F[:,:,64:]))
        self.direct=weights(direct)
        # The outside time traces also constrain five and ten frame lags.
        # Use the expected correlation of demeaned 97-station increments.
        points=cv.offsets(g)[0].astype("d")+.5
        dist=np.linalg.norm(points[:,None]-points[None],axis=-1)
        table={}
        for k in FREQ:
            for w in WIDTH:
                u=np.linspace(-3.65,3.65,37)
                r=(1.+u*w).clip(min=.01)
                mass=r*np.exp(-.5*u*u)
                marginal=1.-j0(k*r[:,None]*dist.ravel()).mean(-1)
                table[k,w]=(r,mass*marginal)
        def value(param):
            k,w,n,p,c=param
            r,mass=table[k,w]
            phase=k*c*r**p
            power=mass*(1.-np.cos(phase))
            return (np.cos(phase[:,None]*np.array([5.,10.]))*power[:,None]).sum(0)/power.sum()
        self.temporal=tensor(np.array([value(t)for t in ps]))

    def moments(self,h,weight):
        _,d=gen.moments(h,self.g)
        v=ctr(d).unflatten(1,(4,5))
        def lag(j):
            x=v[:,:,:-j].flatten(2)
            y=v[:,:,j:].flatten(2)
            return 2.*(x*y).sum(-1)/(x.square().sum(-1)+y.square().sum(-1)).clamp_min(EPS)
        return weight@torch.stack((lag(1),lag(2)),-1)

    def packet(self,h,q):
        m,d,a,lag,md=regime(h,q,self.g)
        u=m@self.W
        v=d@self.W
        w=a@self.J
        def energy(x,y,H):
            return (x[...,None]*y[...,None,:]).flatten(-2)@H
        def read(x,H):return (x@H).unflatten(-1,(self.size,16))
        mm=energy(u,u,self.MM)
        dd=energy(v,v,self.DD)
        aa=energy(w,w,self.AA)
        cr=energy(u,v,self.MD)
        ma=energy(u,w,self.MA)
        da=energy(v,w,self.DA)
        sm=rms(u)[...,None]
        sd=rms(v)[...,None]
        sa=rms(w)[...,None]
        ux=(sd/sm).clamp(1.e-5,25.)
        ax=(sd/sa).clamp(.08,1.e4)
        def relative(L):
            loss=L-L.amax(-1,True)
            return loss.clamp_min(-175.)
        def score(x,y):
            chi=(mm*x.square()+dd+aa*y.square()+2.*(cr*x+ma*x*y+da*y)).clamp_min(EPS)
            return relative(-.5*self.det-36.*(chi/sd.square()).log()+32.*x.log()+8.*y.log()),chi
        ell,chi=score(self.m,self.a)
        free,_=score(ux,ax)
        e0=energy(u,u,self.M0)*self.m.square()+energy(v,v,self.D0)
        e0=relative(-.5*self.det0-32.*(e0.clamp_min(EPS)/sd.square()).log()+32.*self.m.log())
        # A query contributes only its own likelihood. Estimate the
        # historical law from other corners when predicting each proxy.
        n=m.size(1)
        idx=torch.arange(n,device=h.device)[:,None]//5
        mask=(idx!=torch.arange(4,device=h.device)).double()
        hist=mask/mask.sum(-1,True)
        other=hist.repeat_interleave(5,1)/5.
        past=other@ell[:,:20]
        prev=other@free[:,:20]
        noacc=other@e0[:,:20]
        observed=self.moments(h,hist)
        corr=(observed@self.temporal.T)*2.-self.temporal.square().sum(-1)
        t=relative(corr*8.)
        x=sd.squeeze(-1).log()
        L=x-(other@x[:,:20,None]).squeeze(-1)
        difference=(lag-(other@lag[:,:20,None]).squeeze(-1)).abs()
        shifted=(.75*(L.abs()-1.).clamp_min(0.)+2.1*difference)
        trust=(1.+shifted.square()).reciprocal()[...,None]
        common=self.prior
        fixed=.72*ell+common
        joint=fixed+.28*past+.64*t
        reset=fixed+trust*(.28*past+.64*t)
        adaptive=.63*free+common+.20*prev*trust
        observed0=.35*past+common+.85*t
        mix=.7*ell+.23*past*trust+common
        def chosen(which):return reset.masked_fill(~which,-torch.inf)
        scores=torch.stack((reset,fixed,joint,adaptive,chosen(self.p==1.),chosen(self.p==0.),
                 chosen(self.p==2.),.67*e0+.23*noacc*trust+common,
                 mix,chosen(self.width<.44),chosen(self.width>.41),observed0,.45*reset),2)
        probs=scores.softmax(-1)
        zm,zd,za=read(u,self.WM),read(v,self.WD),read(w,self.WA)
        zr=read(v,self.direct)
        z=zm*self.m[:,None]+zd+za*self.a[:,None]
        wf=probs[:,:,3]
        a0=probs[:,:,0]
        def avg(p,r):return (p[...,None]*r).sum(2)
        def spatial(j):return avg(probs[:,:,j],zr)
        # Recover the sign change in acceleration independently of scale.
        loose=avg(wf,zm*ux[...,None]+zd+za*ax[...,None])
        fixed0=avg(a0,zr)
        flip=2.*fixed0-avg(a0,z)
        routes=probs@z
        a1=avg(a0,zd)
        eff=avg(a0,z)
        off=eff-fixed0
        dev=(rms(ctr(z)-ctr(eff[:,:,None])).square()*a0).sum(-1)
        mass=chi*(a0/70.)
        V=mass@self.var
        U=mass@self.total
        conf=(1.-(V+dev)/U.clamp_min(EPS)).clamp(0.,1.)
        trust0=trust.squeeze(-1)
        damp=eff*(.6+.4*conf)[...,None]
        cur=routes[:,:,1]
        mean=routes[:,:,2]
        raw=torch.stack((eff,cur,mean,loose,routes[:,:,4],routes[:,:,5],routes[:,:,6],
            spatial(7),routes[:,:,8],flip,fixed0,off,cur+trust*(mean-cur),a1,
            routes[:,:,9],routes[:,:,10],spatial(1),routes[:,:,11],damp,routes[:,:,12]),2)
        pred=ctr(raw)
        cap=(1.6*sd/rms(pred)).clamp_max(1.)
        pred=pred*cap[...,None]
        amp=sd.squeeze(-1)
        signal=rms(off)/amp
        diag=torch.stack((a0@self.rate,a0@self.width,a0@(self.p==1.).double(),a0.amax(-1),
             a0@self.n,a0@self.m,conf,signal,shifted,lag,md,a0@self.c,
             (a0*t).sum(-1),V/U.clamp_min(EPS),trust0,L),-1)
        assert torch.isfinite(pred).all() and torch.isfinite(diag).all()
        assert pred.size(2)==len(NAMES)and diag.size(-1)==len(INFO)
        return pred,diag


@lru_cache(None)
def bank(g,device):return Bank(g,device)


def packet(h,q,g,block=2):
    model=bank(g,h.device)
    return tuple(map(torch.cat,zip(*(model.packet(a,b)for a,b in zip(h.split(block),q.split(block))))))
