"""Local travelling fronts with unknown direction, profile and coherence.

Estimate a mixture of current scalar fields and their directional
derivatives. Scalar nuisance amplitudes are profiled jointly on each
packet. Historical likelihood can pool shape, direction or neither.
No target data, PDE labels, scales, physical timestamps or file names.
"""
from functools import lru_cache
import torch,numpy as np
from . import generator81 as gen,layout74 as geom,shell75 as s
from .passage import difference,factor
from .design80 import ctr,rms

D=torch.double
EPS=1.e-60
LENGTH=(.8,1.28,2.,3.05,4.4,6.4,9.25,13.4,19.5,29.,45.)
ANGLES=16
ASPECT=(1.,3.,18.)
# Relative nugget is the same for both unit-variance channels.
NOISE=(2.e-6,.006,.13)
RHO=(0.,.60,.938,.997)
K=len(LENGTH)*ANGLES*len(ASPECT)*len(NOISE)*len(RHO)
BEHAVIOR=("Local","Shared","Pooled","Variable","Narrow")
CHANGE=("Signed","Opposite","Masked","Free")
NAMES=tuple(s+c+"87"for s in BEHAVIOR for c in CHANGE)+("Pure87","Isotropic87","Plane87","Front87")
DETAILS=("gain","axis","sign","transfer","broad","entropy","motion","attenuation","change","q","residual")


def blocks(g):
    # Work in a 32-dimensional orthonormal basis of sensor contrasts.
    a=s.sensor(g,0)[0]+.5
    b=np.asarray(geom.CORE)+.5
    t=np.arange(ANGLES)*np.pi/ANGLES
    axis=np.stack((np.cos(t),np.sin(t)),1)
    ell,ix,r=np.meshgrid(np.asarray(LENGTH),np.arange(ANGLES),np.asarray(ASPECT),indexing="ij")
    ell=ell.ravel()
    z=axis[ix.ravel()]
    ratio=r.ravel()
    def shape(x,y):
        h=(x[:,None]-y[None]).reshape(-1,2)
        u=(z@h.T)/ell[:,None]
        v=(z[:,::-1]*np.array([-1.,1.]))@h.T/(ell*ratio)[:,None]
        k=np.exp(-.5*(u*u+v*v))
        return tuple(w.reshape(-1,len(x),len(y))for w in (k,-u*k,(1.-u*u)*k))
    ma,da,aa=shape(a,a)
    mb,db,ab=shape(b,a)
    z0,z1,bb=shape(b,b)
    m=difference(33)
    n=np.eye(16)-1./16.
    M,J,A=m@ma@m.T,m@da@m.T,m@aa@m.T
    U,V,W=n@db@m.T,n@ab@m.T,n@bb@n.T
    return m.T,M,J,A,U,V,W,ell,z,ratio


def build(g):
    basis,M,J,A,U,V,W,r,axis,ratio=blocks(g)
    pack=[]
    for h in NOISE:
        for corr in RHO:
            # d = corr * directional derivative of m + independent
            # unit-variance derivative with the same spatial covariance.
            a,c=M+h*np.eye(32),A+h*np.eye(32)
            b=corr*J
            def cat(*rows):
                return np.concatenate([np.concatenate(w,axis=2)for w in rows],axis=1)
            full=cat((a,b.transpose(0,2,1),corr*U.transpose(0,2,1)),
                     (b,c,V.transpose(0,2,1)),(corr*U,V,W))
            inv,ld,F,S=factor(full,64)
            P=inv.transpose(0,2,1)@inv
            k=P.shape[0]
            item=(P[:,:32,:32],P[:,32:,32:],P[:,:32,32:],ld,
                  F[:,:,:32],F[:,:,32:],np.trace(S,axis1=-2,axis2=-1)/16.,
                  np.trace(W,axis1=-2,axis2=-1)/16.,r,axis,ratio,np.full(k,corr),np.full(k,h))
            pack.append(item)
    arrays=tuple(np.concatenate(t,axis=0)for t in zip(*pack))
    assert arrays[0].shape==(K,32,32)
    assert arrays[6].min()>-1.e-9 and (arrays[7]-arrays[6]).min()>-1.e-9
    return basis,arrays


class Estimator:
    def __init__(self,g,device):
        B,R=build(g)
        def tensor(z):return torch.as_tensor(np.ascontiguousarray(z),device=device,dtype=D)
        self.g=g
        self.base=tensor(B)
        self.a,self.c,self.b=[tensor(p.reshape(K,-1).T)for p in R[:3]]
        self.det=tensor(R[3])
        self.m,self.d=[tensor(x.transpose(2,0,1).reshape(32,-1))for x in R[4:6]]
        self.var,self.unseen,self.length,self.axis,self.aspect,self.rho,self.noise=map(tensor,R[6:])
        j=torch.arange(K,device=device)
        self.free=((j//(K//len(NOISE)))*(K//len(NOISE))+j%(K//len(NOISE)//len(RHO)))
        self.prior=-(self.aspect>10.).double()*.76-(self.rho>0.).double()*.75
        self.prior-=.65*(self.length>22.).double()
        self.prior-=.50*(self.noise<.0001).double()
        self.prior-=.25*(self.rho>.99).double()
        self.moment=torch.stack((self.axis[:,0].square()-self.axis[:,1].square(),
                              2.*self.axis.prod(-1)),-1)

    def energy(self,m,d):
        u=ctr(m)@self.base
        v=ctr(d)@self.base
        xm,xd=rms(u),rms(v)
        good=(xm>1.e-29)&(xd>1.e-29)
        a=u/xm[...,None]
        b=v/xd[...,None]
        def outer(t,y):return (t[...,None]*y[...,None,:]).flatten(-2)
        s=(outer(a,a)@self.a).clamp_min(EPS)
        t=(outer(b,b)@self.c).clamp_min(EPS)
        e=outer(a,b)@self.b
        cross=(s*t).sqrt()
        # a is midpoint, b change. Profiling multiplies the midpoint
        # by sqrt(t/s). A sign swap negates the cross contribution.
        motion=(e/cross).clamp(-.999999999,.999999999)
        p=-.5*self.det-32.*((cross/32.).log()+motion.log1p())
        n=-.5*self.det-32.*((cross/32.).log()+(-motion).log1p())
        both=torch.stack((p,n),-2)
        best=both.amax((-1,-2),keepdim=True)
        score=(both-best).clamp_min(-165.)
        score=torch.where(good[...,None,None],score,0.)
        return a,b,(t/s).sqrt(),score,xd,good

    def packet(self,h,q):
        x,y=geom.gather(h,self.g)
        cur=torch.cat((x[:,:,0],q),1)
        m,d=gen.packet(cur,self.g)
        a,b,gamma,score,xd,good=self.energy(m,d)
        B,T=xd.shape
        mask=torch.arange(T,device=h.device)[:,None]//5!=torch.arange(20,device=h.device)[None]//5
        G=mask.double()
        G=G/G.sum(1,True)
        past=torch.logsumexp(.40*score[:,:20],-2)
        same=(G@score[:,:20].flatten(-2)).unflatten(-1,(2,K))
        common=(G@past)[:,:,None]
        # Conditional observation evidence for the sign and its commonality
        # across exterior regions. A paired comparison freezes the spatial
        # weights and only changes the cross-channel part of the estimate.
        tau=.68
        local=tau*score
        pooled=local+.60*common
        joint=local+.22*same
        raw=torch.stack((local,joint,pooled,.35*score+.38*common,.92*score),2)
        raw+=self.prior
        post=raw.flatten(-2).softmax(-1).unflatten(-1,(2,K))
        sym=post.sum(-2)
        skew=post[...,0,:]-post[...,1,:]
        nofit=raw[:,:,0,0].masked_fill(self.rho>0.,-torch.inf)
        iso=nofit.masked_fill(self.aspect>1.,-torch.inf)
        line=nofit.masked_fill(self.aspect<6.,-torch.inf)
        front=raw[:,:,0].masked_fill(self.aspect<6.,-torch.inf).flatten(-2).softmax(-1).unflatten(-1,(2,K))
        weights=torch.cat((sym,front.sum(-2).unsqueeze(-2)),2)
        shift=torch.cat((skew,(front[...,0,:]-front[...,1,:]).unsqueeze(-2)),2)
        indep=torch.stack((nofit,iso,line),2).softmax(-1)
        base=(b@self.d).unflatten(-1,(K,16))
        mean=(a@self.m).unflatten(-1,(K,16))
        increment=weights@base
        moved=(shift*gamma.unsqueeze(-2))@mean
        frozen=weights@base.index_select(-2,self.free)
        primary=torch.stack((increment+moved,increment-moved,increment,frozen),-2)
        vec=torch.cat((primary[:,:,:-1].flatten(2,3),indep@base,primary[:,:,-1,:1]),2)
        vec=torch.where(good[...,None,None],vec,vec[:,:,len(BEHAVIOR)*4:len(BEHAVIOR)*4+1])
        result=ctr(vec)*xd[...,None,None]
        cap=1.45*rms(ctr(d))
        result=result*(cap[...,None]/rms(result)).clamp_max(1.)[...,None]
        assert result.size(2)==len(NAMES)
        u=sym[:,:,0]
        k=skew[:,:,0]
        entropy=-(u*u.clamp_min(EPS).log()).sum(-1)
        test=torch.logsumexp(raw[:,:,0].flatten(-2),-1)-torch.logsumexp(nofit,-1)-np.log(2.)
        slope=((k*self.rho)@self.axis)
        known=(u*(self.unseen-self.var)).sum(-1)/(u*self.unseen).sum(-1).clamp_min(EPS)
        confidence=torch.stack((test,torch.linalg.vector_norm(u@self.moment,dim=-1),
                torch.linalg.vector_norm(slope,dim=-1),(u*self.rho).sum(-1),
                (u*self.aspect.log()).sum(-1),entropy,rms(moved[:,:,0]),known,
                (u*self.length.log()).sum(-1),good.double(),(u*self.noise).sum(-1)),-1)
        return result,confidence,slope


@lru_cache(None)
def bank(g,device):return Estimator(g,device)


def packet(h,q,g,batch=2):
    op=bank(g,h.device)
    z=[op.packet(a,b)for a,b in zip(h.split(batch),q.split(batch))]
    return tuple(map(torch.cat,zip(*z)))
