"""Nonparametric spatial continuation with a mixture of roughness scales.

A bank of smooth and rough anisotropic kernels fits mixtures of
correlation lengths. Hyperparameters are scored on all observed
exterior changes, independently for each historical deletion. Use
amplitude-profiled likelihoods and additional evidence from lagged
increments and the observed local midpoint.
"""
from functools import lru_cache
import numpy as np,torch
from . import layout74 as geom, generator81 as gen, shell75 as shell, cov79 as cv
from .design80 import ctr,rms
from .passage import factor,difference

LENGTH=(.65,1.3,2.45,4.1,6.6,10.,15.,22.,34.,51.,85.)
RATIOS=((1.,0.),)+tuple((r,t*np.pi/10.)for r in (1.9,3.8,12.)for t in range(10))
SHAPE=("Gauss","Matern","ScaleMix","Rough","Heavy","Power","Front")
NOISE=(1.e-7,.0005,.055)
S=len(SHAPE)
K=len(LENGTH)*len(RATIOS)*S*len(NOISE)
NAMES=("Aniso","Matern","Smooth","Euclid","History","Free","Shift","Local",
       "Extrapolate","Wide","Narrow","Median","Wiener","Calibrated","Double",
       "Short","Long","Near","Saturated","Round","OnlyPast","Mean","NoHistory",
       "Rough","Heavy","ScaleMix","LocalAxis","Anchor","Aligned","Each")
DETAILS=("width","direction","anisotropy","saturation","noise","risk","spread","confidence",
         "evidence","change","shift","slope","purity","trust","difference","strength")
EPS=1.e-60


def params():
    e,i,k,v=np.meshgrid(LENGTH,np.arange(len(RATIOS)),np.arange(S),NOISE,indexing="ij")
    s,d=np.array(RATIOS)[i.ravel()].T
    return np.stack((e.ravel(),s,d,k.ravel(),v.ravel()),-1)


def kernel(x,p):
    ell,ratio,angle,kind,nug=p.T
    axis=np.stack((np.cos(angle),np.sin(angle)),-1)
    z=(axis@x.T)/ell[:,None]
    v=(axis[:,::-1]*[-1.,1.])@x.T/(ell*ratio)[:,None]
    square=lambda t:(t[:,:,None]-t[:,None,:])**2
    a=square(z)
    b=square(v)
    d=a+b
    r1=np.sqrt(3.*d)
    gaussian=np.exp(-.5*d)
    mat=(1.+r1)*np.exp(-r1)
    scale=.925*gaussian+.075*np.exp(-4.*d)
    rough=.79*gaussian+.21*np.exp(-np.sqrt(2.*d))
    heavy=(1.+.5*d)**(-1.)
    power=np.exp(-.5*(d+1.e-16)**.41)
    front=(1.-a)*gaussian
    weights=[gaussian,mat,scale,rough,heavy,power,front]
    cov=np.choose(kind.astype(np.int64)[:,None,None],weights)
    return cov


def build(g):
    pts=cv.offsets(g)[0].astype("d")+.5
    # Use two recent values at 97 sites and a separate lagged likelihood
    # at nine sites. The latter also applies to the current request.
    u=np.r_[0:33,81:97]
    proj=np.zeros((48,49))
    proj[:32,:33]=difference(33)
    proj[32:,33:]=np.eye(16)-1./16.
    full=difference(97)
    d=difference(9)
    P=params()
    blocks=[]
    for begin in range(0,K,112):
        p=P[begin:begin+112]
        w=kernel(pts,p)
        m=proj@w[:,u][:,:,u]@proj.T
        i=np.arange(32)
        m[:,i,i]+=p[:,4,None]
        q=full@w@full.T
        q+=np.eye(96)*p[:,4,None,None]
        h=d@w[:,:9,:9]@d.T+np.eye(8)*p[:,4,None,None]
        def split(x,n):
            W,L,F,Z=factor(x,n)
            return W.transpose(0,2,1)@W,L,F,Z
        prec,ld,mu,cov=split(m,32)
        ph,lh,_,_=split(q,96)
        pa,la,_,_=split(h,8)
        trace=lambda z:np.trace(z,axis1=1,axis2=2)/16.
        blocks.append((prec,ld,mu,ph,lh,pa,la,trace(cov),trace(m[:,32:,32:])))
    return P,[np.concatenate(x)for x in zip(*blocks)]


def moments(h,q,g):
    x0,_=geom.gather(h,g)
    cur=torch.cat((x0[:,:,0],q),1)
    m,v=gen.packet(cur,g)
    hist,u=gen.moments(h,g)
    prev=cur[...,9:18].double()-cur[...,:9].double()
    return m,v,hist,u,prev


class Library:
    def __init__(self,g,device):
        self.g=g
        arr=lambda x:gen.tensor(x,device)
        p,b=build(g)
        self.d,self.dh,self.da=(arr(difference(i).T)for i in (33,97,9))
        def mat(z):return arr(z.reshape(K,-1).T)
        def A(z):return arr(z.transpose(2,0,1).reshape(32,-1))
        self.P,self.ld,self.F,self.H,self.lh,self.U,self.lu,self.V,self.B=[
            fn(z)for fn,z in zip((mat,arr,A,mat,arr,mat,arr,arr,arr),b)]
        self.ell,self.r,self.a,self.k,self.n=arr(p).unbind(-1)
        self.vec=torch.stack(((2.*self.a).cos(),(2.*self.a).sin()),-1)
        prior=(self.r==1.).double()*np.log(10.)-.26*self.r.log()-.45*(self.k==6).double()
        self.prior=prior-.26*(self.ell>34.).double()
        self.kind=torch.eye(S,dtype=torch.double,device=device)[self.k.long()]

    def evidence(self,y,mat,ld):
        x=y.flatten(0,1)
        m=x.size(1)
        q=(x[:,:,None]*x[:,None,:]).flatten(1,2)@mat
        s=x.square().sum(1,True)
        a=q.clamp_min(EPS)
        b=-.5*(ld+m*(a/s.clamp_min(EPS)).log())
        b=torch.where(s>1.e-56,b-b.amax(1,True),0.)
        return b.unflatten(0,y.shape[:2]).clamp_min(-165.),(a/(m-2.)).unflatten(0,y.shape[:2])

    def packet(self,h,q):
        m,v,hm,hv,prev=moments(h,q,self.g)
        x=ctr(v)@self.d
        ell,chi=self.evidence(x,self.P,self.ld)
        level,_=self.evidence(ctr(m)@self.d,self.P,self.ld)
        old,_=self.evidence(ctr(hv)@self.dh,self.H,self.lh)
        past,_=self.evidence(ctr(hm)@self.dh,self.H,self.lh)
        lag,_=self.evidence(ctr(prev)@self.da,self.U,self.lu)
        T=v.size(1)
        mask=torch.arange(T,device=h.device)[:,None]//5!=torch.arange(20,device=h.device)[None]//5
        wt=mask.double()/mask.sum(-1,True)
        support=wt@old.clamp_min(-100.)
        base=wt@past.clamp_min(-95.)
        excess=(ell.softmax(-1)*(-support)).sum(-1)
        agreement=1./(1.+(excess/45.).square())
        relay=.74*ell+.21*support+self.prior
        now=.77*ell+self.prior
        sparse=.63*ell+.21*level+.29*lag+self.prior
        current=now+.17*lag
        adapted=current+agreement[...,None]*.22*support
        diverse=.61*ell+.09*level+.18*lag+.11*support+self.prior
        prior=.46*support+self.prior+0.*ell
        both=.58*ell+.29*level+.35*lag+.16*support+.07*base+self.prior
        def restrict(z,cond):return z.masked_fill(~cond,-torch.inf)
        logits=torch.stack((adapted,restrict(adapted,self.k==1.),restrict(adapted,self.k==0.),
             restrict(adapted,self.r==1.),relay,now,diverse,sparse,both,
             .42*ell+.082*support+self.prior,1.2*ell+.22*support+self.prior,
             restrict(adapted,self.ell<8.),restrict(adapted,self.ell>9.),
             restrict(adapted,self.n>=.0005),restrict(adapted,self.k==6.),
             restrict(now,self.r==1.),prior,.68*ell+.20*level+self.prior,current,
             restrict(adapted,self.k==3.),restrict(adapted,self.k==4.),
             restrict(adapted,self.k==2.),restrict(now,self.r>1.),
             .76*ell+.38*lag+.28*support+self.prior,
             .62*ell+.13*level+.19*lag+.095*support+.06*base+self.prior),2)
        p=logits.softmax(-1)
        z=(x@self.F).unflatten(-1,(K,16))
        all0=p@z
        a=p[:,:,0]
        primary=all0[:,:,0]
        uncertainty=a*chi
        err=uncertainty@self.V
        prior=uncertainty@self.B
        residual=(a*rms(z-primary[:,:,None]).square()).sum(-1)
        n=primary.square().mean(-1)
        c=(1.-(err+residual)/prior.clamp_min(EPS)).clamp(0.,1.)
        energy=n/(err+residual+n).clamp_min(EPS)
        # Geometric median of the conditional means at a robust scale.
        median=primary
        for _ in range(4):
            w=a/(rms(z-median[:,:,None])+.012*rms(primary)[...,None])
            w=w/w.sum(-1,True).clamp_min(EPS)
            median=torch.einsum("bti,btil->btl",w,z)
        damp=primary*(.50+.50*energy)[...,None]
        cautious=primary*(.52+.48*c)[...,None]
        soft=.44*primary+.56*all0[:,:,5]
        group_mass=a@self.kind
        balance=(group_mass@self.kind.T).clamp_min(1.e-15)
        simple=torch.einsum("bti,btil->btl",a/balance,z)/S
        out=torch.cat((all0[:,:,:11],torch.stack((median,damp,cautious,soft),2),
                       all0[:,:,11:],simple[:,:,None]),2)
        scale=rms(ctr(v))
        out=ctr(out)*(1.5*scale[...,None]/rms(ctr(out))).clamp_max(1.)[...,None]
        angle=(a@self.vec).norm(dim=-1)
        sz=(a@self.ell.log())
        diag=torch.stack((sz,angle,a@self.r.log(),a@self.kind[:,6],a@self.n,err/prior.clamp_min(EPS),
            residual/prior.clamp_min(EPS),c,energy,rms(primary)/scale,excess,
            (rms(ctr(prev))/scale).log(),a.amax(-1),agreement,
            rms(primary-all0[:,:,5])/scale,group_mass.amax(-1)),-1)
        assert out.size(2)==len(NAMES)and diag.size(2)==len(DETAILS)
        assert out.isfinite().all()and diag.isfinite().all()
        return out,diag


@lru_cache(None)
def model(g,device):return Library(g,device)


def packet(h,q,g,batch=3):
    f=model(g,h.device)
    return tuple(map(torch.cat,zip(*(f.packet(a,b)for a,b in zip(h.split(batch),q.split(batch))))))
