"""Continuation with unknown initial state and a profiled discrete phase law.

Fit the historical movie by regularized variable projection. The rate,
shape and amplitudes are inferred independently for every new history.
Since the time of each request is unavailable, profile a range of
elapsed times from its own packet. Neither endpoint nor run ID appears.
"""
from functools import lru_cache
import torch,numpy as np
from . import propagation93 as law,layout74 as geom,generator81 as gen
from .design80 import ctr,rms

D=torch.double
EPS=1.e-36
FAMILY=("Drift","Cubic","Branch","Diffusive")
LAG=tuple(range(24,109))
NAMES=("Movie","Initial","Earlier","NoInitial","Correction","Inverted","Packet",
       "Checked","Damped","Vote")
META=("rate0","rate1","diffusion","fit","validation","regularizer","clock",
      "fit_now","fit_after","spread","motion","gain","energy","reliability",
      "peak","energy_ratio","prior_clock","prior_error","fit_units","uncertainty","confidence_band",
      "prior_band","precision_ratio","conditional_gain","forecast_rank")


def transpose(x):return x.transpose(-2,-1)


def xy(x):
    return torch.cat((x.real,-x.imag),-1)


def phase(v):
    return torch.complex(v.cos(),v.sin())


def rms2(x):
    return (x*x).mean(-1).clamp_min(EPS)


def unit(x):
    return x/rms(x)[...,None]


def scalar(x):
    return torch.linalg.vector_norm(x,dim=-1)


def cholesky(A):
    L,err=torch.linalg.cholesky_ex((A+transpose(A))*.5)
    if (err!=0).any():raise RuntimeError("singular profiled system")
    return L


def ridge(obs,y,lam):
    n=obs.size(-1)
    G=transpose(obs)@obs
    I=torch.eye(n,device=obs.device,dtype=D)
    L=cholesky(G+lam[...,None,None]*I)
    def solve(x):
        return torch.cholesky_solve(transpose(obs)@x,L)
    b=solve(y[...,None]).squeeze(-1)
    return b,L,solve


def project(z,P):
    return torch.einsum("...ni,...i->...n",P,z)


def speed_bound(v,bound):
    return v*(bound/scalar(v).clamp_min(1.e-30)).clamp_max(1.)[...,None]


class Basis:
    def __init__(self,g,device,length=160.,radius=25):
        self.g=g
        addr=geom.past(g)[0]
        self.coords=gen.tensor(addr,device)
        self.query=gen.tensor(geom.array(g)[0],device)
        self.target=gen.tensor(geom.TARGET,device)
        self.lags=gen.tensor(LAG,device)
        self.t=gen.tensor(addr[:,2],device)
        self.hold=self.t>=21
        # A finite spatial dictionary. Its length and upper frequency
        # are shared with some development simulations. Vary separately.
        space=np.mgrid[-radius:radius+1,-radius:radius+1].reshape(2,-1).T
        space=space[(space[:,0]>0)|((space[:,0]==0)&(space[:,1]>0))]
        space=space[np.linalg.norm(space,axis=1)<=radius]
        self.k=gen.tensor(space*2.*np.pi/length,device)
        self.r=self.k.norm(dim=-1)
        self.count=len(space)
        self.uk,self.mapping=torch.unique(self.coords[:,:2],dim=0,return_inverse=True)
        self.ph=phase(self.uk@self.k.T)
        self.pe=phase(torch.cat((self.query[:,:2],self.target[:,:2]),0)@self.k.T)
        self.times,self.take=torch.unique(self.t,return_inverse=True)
        self.age=torch.cat((self.query[:,2],self.target[:,2]),0)
        self.first=law.bank(g,device)

    def initial(self,h,modes,choices,restrict=True):
        mid,inc=gen.moments(h,self.g)
        if restrict:
            # Repeat the fourth old window in place of the withheld fifth
            # when initializing the regressions. No held observation enters.
            take=torch.arange(20,device=h.device)
            take[4::5]=take[4::5]-1
            mid,inc=mid[:,take],inc[:,take]
        a,b,na,nb,phase0,w,meta=self.first.measure(ctr(mid),ctr(inc))
        # Low-dimensional variance tensor for the modes. The leading
        # eigenvector can have either sign.
        k=self.first.k
        band=a+.16*b
        band=band/band.sum(1,True).clamp_min(EPS)
        gram=torch.einsum("bi,iu,iv->buv",band,k,k)
        D,V=torch.linalg.eigh(gram)
        sigma=D.clamp(5.e-5,1.4).sqrt()
        ratio=(sigma[:,1]/sigma[:,0]).clamp(.9,5.)
        xy=self.k@V
        r=xy[...,0].square()*ratio[:,None].square()+xy[...,1].square()
        peak=(sigma[:,1]*1.20).clamp(.045,1.15)
        mag=((r.sqrt()/peak[:,None]-1.)/.53).square()
        prior=(-.5*mag).exp()+.008*(-.45*r/peak[:,None].square()).exp()+1.e-6
        # Highest mass with deterministic ties broken by the k index.
        if modes<self.count:
            j=prior.topk(modes,sorted=True).indices
        else:
            j=torch.arange(self.count,device=h.device)[None].expand(len(h),-1)
        mass=prior.gather(1,j)
        scale=(mass/mass.sum(1,True)).sqrt()
        k=self.k[j]
        r=self.r[j]
        # Coefficients in phase increment per stored frame, allowing
        # either direction. All profiles use at most three coordinates.
        z=torch.zeros_like(meta[:,0])
        drift=speed_bound(meta[:,:2]*1.135,5.)
        cubic=speed_bound(meta[:,3:5]*1.18,16.)
        radial=w[:,6,0]/self.first.r[0]
        rad=torch.stack((radial.clamp(-5.,5.)*1.13,z),1)
        guess=torch.stack((drift,cubic,rad,drift),1)[:,choices]
        diff=guess[...,0]*0.
        code=torch.as_tensor(choices,device=h.device)
        diff=diff+.055*(code==3)
        init=torch.cat((guess,diff[...,None]),-1)
        direction=(code==3).double()[None,:,None]
        forms=torch.stack((k,k*r[...,None].square(),
                           torch.stack((r,r*0.),-1),k),1)[:,choices]
        basis=torch.cat((forms,(r[:,None,:].square()*direction)[...,None]),-1)
        mu=h.double()[:,~self.hold].mean(-1)
        scale0=rms(ctr(h.double()[:,~self.hold])).clamp_min(1.e-26)
        y=(h.double()-mu[:,None])/scale0[:,None]
        return dict(theta=init,atom=basis,indices=j,scale=scale,amplitude=scale0,
                    mean=mu,data=y,nug=na,law=code,signature=meta)

    def profile(self,item,theta):
        k=item['atom']
        inc=-(k[...,:2]*theta[...,None,:2]).sum(-1)
        loss=-k[...,2]*theta[...,2:3]
        return torch.complex(loss,inc)

    def design(self,item,theta,validation=True):
        inc=self.profile(item,theta)
        ts=self.times
        u=item['indices']
        off=self.ph.T[u].transpose(1,2)
        # Single vectorization on the measured time and space sets.
        multiplier=torch.exp(inc[...,None,:]*ts[:,None])*item["scale"][:,None,None,:]
        idx=~self.hold if validation else torch.ones_like(self.hold)
        A=off[:,None,self.mapping[idx]]*multiplier[:,:,self.take[idx]]
        return A,idx

    def mean_correction(self,A,y):
        return A-A.mean(-2,True),y-y.mean(-1,True)

    def solve(self,item,theta,ridge0,validation):
        A,idx=self.design(item,theta,validation)
        x=xy(A)
        y=item["data"][:,None,idx].expand_as(x[...,0])
        H,o=self.mean_correction(x,y)
        b,L,solve=ridge(H,o,ridge0)
        res=o-project(b,H)
        return b,L,solve,res,A,H

    def refine(self,item,theta,steps=6,floor=.00003,validation=True):
        y=item["data"]
        lam=theta[...,0]*0.+floor
        I=torch.eye(3,device=y.device,dtype=D)
        best=theta.clone()
        loss=torch.full_like(lam,torch.inf)
        ts=self.t[~self.hold] if validation else self.t
        mu=torch.full_like(lam,.02)
        for k in range(steps+1):
            b,L,solve,res,A,P=self.solve(item,theta,lam,validation)
            obj=res.square().sum(-1)+lam*b.square().sum(-1)
            good=obj<loss
            best=torch.where(good[...,None],theta,best)
            loss=torch.where(good,obj,loss)
            if k==steps:break
            # Differentiate the fitted values holding amplitudes fixed.
            # Eliminate their linear part by a Schur complement before
            # solving the normal equations for the remaining coefficients.
            u,v=b.chunk(2,-1)
            z=torch.complex(u,v)
            psi=-1j*z
            W=item["atom"]
            M=torch.cat((psi[...,None]*W[...,:2],-z[...,None]*W[...,2:]),-1)
            J=(A@M).real*ts[None,None,:,None]
            J=J-J.mean(-2,True)
            U=J-P@solve(J)
            norm=(transpose(U)@J)
            step=(transpose(J)@res[...,None])
            delta=cholesky(norm+I*(norm.diagonal(dim1=-1,dim2=-2).abs()*
                                    mu[...,None]+.0001)[...,None,:])
            d=torch.cholesky_solve(step,delta)[...,0]
            # Backtrack a failed attempt using the previous accepted step.
            if k:
                d=torch.where(good[...,None],d,prior*.35)
            prior=d
            mu=torch.where(good,(mu*.44).clamp_min(.00002),(mu*3.).clamp_max(.3))
            trial=best+d
            theta=torch.cat((trial[...,:2].clamp(-22.,22.),trial[...,2:3].clamp(0.,.35)),-1)
        return best

    def replay(self,item,theta,reg):
        b,L,solve,res,A,P=self.solve(item,theta,reg,True)
        yy=item["data"]
        val=self.hold
        H=self.profile(item,theta)
        K=self.ph.T[item['indices']].transpose(1,2)
        movie=K[:,None,self.mapping[val]]*torch.exp(H.unsqueeze(-2)*self.t[val,None])
        pred=project(b,xy(movie*item["scale"][:,None,None,:])-xy(A).mean(-2,True))
        pred=pred+yy[:,None,~val].mean(-1,True)
        delta=pred-yy[:,None,val]
        scale=rms(yy[:,None,val])
        return rms(res),rms(delta)/scale

    def train(self,h,choices=(0,1,2,3),modes=178,steps=6,floor=.00003):
        item=self.initial(h,modes,choices)
        theta=self.refine(item,item["theta"],steps,floor)
        reg=theta[...,0]*0.+floor
        train,valid=self.replay(item,theta,reg)
        pick=valid.argmin(1)
        item.update(chosen=pick,fit=train,valid=valid,rate=theta,regularizer=reg)
        return item

    def choose(self,item,which=None):
        if which is None:which=item["chosen"]
        ix=torch.arange(len(which),device=which.device)
        ans={**item}
        for k in ("atom","theta","rate","fit","valid","regularizer"):
            ans[k]=item[k][ix,which,None]
        ans["law"]=item["law"][which]
        return ans

    def track(self,item,theta):
        # Covariance grid used with the mean fitted to preceding observations.
        inc=self.profile(item,theta)[:,0]
        shifts=self.age
        A=self.pe.T[item['indices']].transpose(1,2)
        B=A*torch.exp(inc[:,None,:]*shifts[:,None])*item["scale"][:,None]
        X,Y=B[:,:75],B[:,75:]
        Y=Y[:,16:]-Y[:,:16]
        return inc,X,Y-Y.mean(1,True)

    def predict(self,item,q,refine=1,floor=None):
        # The first 4 historical times are the in-sample times. The
        # penultimate diagnostic above is frozen before using all 5.
        theta=item["rate"]
        reg=item["regularizer"] if floor is None else item["regularizer"]*0.+floor
        if refine:
            theta=self.refine(item,theta,refine,reg,False)
        b,L,_,res,A,X=self.solve(item,theta,reg,False)
        mu=xy(A[:,0]).mean(1,True)
        y=item["data"].mean(-1,True)
        b=b[:,0]
        L=L[:,0]
        x=(q.double()-item["mean"][:,None,None])/item["amplitude"][:,None,None]
        x=x-y[:,None]
        rate,H,T=self.track(item,theta)
        u,v=b.chunk(2,-1)
        amp=torch.complex(u,v)
        phase=torch.exp(self.lags[:,None]*rate[:,None])
        movie=amp.unsqueeze(-2)*phase
        estimate=(movie@transpose(H)).real-project(b,mu)[:,None]
        K=rms(x[:,:,None]-estimate[:,None])/rms(x)[:,:,None]
        # Predictive model evidence for each possible elapsed time,
        # conditioning on the actual measured histories and including a
        # volume penalty for wide state uncertainty. Process a bounded
        # number of times together to avoid a large joint covariance.
        I=torch.eye(75,device=L.device,dtype=D)
        energy=[]
        logvol=[]
        for part in phase.split(9,1):
            U=xy(H[:,None]*part[:,:,None])-mu[:,None]
            Z=torch.linalg.solve_triangular(L,transpose(U.flatten(1,2)),upper=False)
            Z=transpose(Z).unflatten(1,(part.size(1),-1))
            R=Z@transpose(Z)
            B=cholesky(R+I)
            r=x.transpose(-1,-2)[:,None]-(U@b[:,None,:,None])
            e=torch.linalg.solve_triangular(B,r,upper=False)
            energy.append(e.square().sum(2))
            logvol.append(2.*B.diagonal(dim1=-2,dim2=-1).log().sum(-1))
        total=torch.cat(energy,1).transpose(-1,-2)
        volume=torch.cat(logvol,1)[:,None]
        regp=reg+item["fit"].square()
        tol=(.20*regp+.80*rms(res).square()).clamp_min(1.e-12)
        base=tol*75.
        # Profile residual scale to prevent vanishing observation noise
        # from selecting an implausibly late time by a single outlier.
        E=(total/base[...,None]).clamp_min(1.e-36)
        V=volume/75.
        rank=-(E+.048).log()-V
        best=rank.argmax(-1)
        score=K.gather(2,best[...,None]).squeeze(-1)
        weights=(rank*22.).softmax(-1)
        relative=(total.gather(2,best[...,None]).squeeze(-1).clamp_min(EPS)/75.).sqrt()/rms(x)
        confidence=weights.amax(-1)
        test=E.gather(2,best[...,None]).squeeze(-1)
        target=(movie@transpose(T)).real
        earlier=weights@target
        choice=phase.gather(1,best[...,None].expand(-1,-1,phase.size(-1)))
        projected=xy(H[:,None]*choice[:,:,None])-mu[:,None]
        current=xy(T[:,None]*choice[:,:,None])
        innovation=x-project(b[:,None],projected)
        signal=project(b[:,None],current)
        def conditioned(W,L,value):
            n=W.shape[1]
            Z=torch.linalg.solve_triangular(L,transpose(W.flatten(1,2)),upper=False)
            Z=transpose(Z).unflatten(1,(n,-1))
            cov=Z@transpose(Z)
            I=torch.eye(75,device=L.device,dtype=D)
            system=cov[...,:75,:75]+I
            P=cov[...,75:,:75]
            factor=cholesky(system)
            U=torch.cholesky_solve(value[...,None],factor)
            H=torch.linalg.solve_triangular(factor,transpose(P),upper=False)
            trace=cov[...,75:,75:].diagonal(dim1=-1,dim2=-2).mean(-1)
            available=H.square().sum((-2,-1))/16.
            residual=(trace-available).clamp_min(0.)
            return (P@U).squeeze(-1),residual,trace,available
        U=torch.cat((projected,current),-2)
        delta,total_risk,trace,gained=conditioned(U,L,innovation)
        updated=signal+delta
        ref=conditioned(U,L,x)[0]
        free,prior_risk,prior_var,_=conditioned(U,torch.eye(L.size(-1),device=L.device,dtype=D).expand_as(L)*
                          reg[:,0,None,None].sqrt(),x)
        z=ctr(updated)
        exposure=item["amplitude"][:,None]
        raw=rms(ctr(gen.packet(q,self.g)[1]))/exposure
        diff=rms(z-ctr(signal))/raw
        eta=rms(z)/raw
        # Profile validation and projection error are both required.
        valid=item["valid"]
        wt=(.33+.67*confidence)/(1.+(valid/.5)**2+(relative/.027)**2)
        trust=(valid<.60)&(relative<.08)&(confidence>.50)&(eta<2.5)
        simple=torch.where(trust[...,None],z,free)
        vote=wt[...,None]*z+(1.-wt[...,None])*free
        out=torch.stack((z,signal,earlier,ref,delta,signal-delta,free,
                  simple,wt[...,None]*z,vote),2)
        out=ctr(out)
        out=out*(2.5*raw[...,None]/rms(out)).clamp_max(1.)[...,None]*exposure[...,None,None]
        mass=(weights[...,None]*rms(target[:,None]-earlier[:,:,None])[...,None]).sum(2).squeeze(-1)
        risk=(total_risk*reg).sqrt()/raw
        penalty=(total_risk*tol*test.clamp_min(1.)).sqrt()/raw
        values=(*theta[...,:3].unbind(-1),rms(res),valid,reg,self.lags[best],score,
                relative,mass/raw,eta,diff,rms(ctr(x)),wt,
                confidence,test,self.lags[K.argmin(-1)],K.amin(-1),item["fit"],risk,penalty,
                (prior_risk*reg).sqrt()/raw,total_risk/prior_risk.clamp_min(EPS),
                gained/trace.clamp_min(EPS),rank.amax(-1))
        diag=torch.stack(torch.broadcast_tensors(*values),-1)
        assert diag.shape==(*q.shape[:2],len(META)) and torch.isfinite(diag).all()
        assert torch.isfinite(out).all()and out.size(2)==len(NAMES)
        return out,diag


@lru_cache(None)
def basis(g,device,length=160.,radius=25):
    return Basis(g,device,length,radius)
