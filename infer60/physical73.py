"""One physical bank for inference and for the six candidate experiments.

Empirical histories only enter through exterior records. Each atom gives
the joint law of the pilot, its additional readings and the centered response.
A constant level per increment frame is an unobserved nuisance.
"""
from functools import lru_cache
import numpy as np
from scipy.special import j0
import torch
from reach53.aperture import design,CORE
from .passage import difference,factor
from . import evidence72 as e

GROUPS=("Free","Smooth","Rough","Shell","Band","Advect","Compress","Texture","Wake")
STATIC=4


def specs():
    for l in (.96,1.7,3.,5.3,9.3,16.3,28.6,50.,90.):
        for f in range(5):
            for eta in (.000001,.015):
                yield (f,l,0.,eta,0.)
        for angle in np.arange(8)*(np.pi/4):
            for speed in (.116,.54):
                yield (5,l,angle,.0015,speed)
        for angle in np.arange(4)*(np.pi/4):
            yield (6,l,angle,.0006,.20)
            yield (7,l,angle,.015,.0)
            yield (8,l,angle,.006,.35)


SPECS=tuple(specs())
K=len(SPECS)
F=len(GROUPS)
assert K==342


def diff(layout,device):
    where={tuple(site):j for j,site in enumerate(layout)}
    pairs=[(i,where[x,y,t-1])for i,(x,y,t)in enumerate(layout)if(x,y,t-1)in where]
    a,b=np.asarray(pairs).T
    times=layout[a,-1]
    # Within each frame, pilot stations precede other stations. Construct
    # the pilot contrast basis first. Earlier paid levels with no adjacent
    # second measurement are not silently counted as a difference.
    first=[]
    rest=[]
    for j in sorted(set(times.tolist()),reverse=True):
        loc=np.flatnonzero(times==j)
        # In Long, a pilot endpoint can acquire a new predecessor only
        # after the purchase. Both indices must belong to the free pilot.
        take=(a[loc]<27)&(b[loc]<27)
        n=int(take.sum())
        assert take[:n].all()
        d=np.zeros((len(loc)-1,len(a)))
        d[:,loc]=difference(len(loc))
        first.extend(d[:max(n-1,0)])
        rest.extend(d[max(n-1,0):])
    u=np.stack(first+rest)
    assert len(first)==16 and np.allclose(u@u.T,np.eye(len(u)))
    return torch.as_tensor(a,device=device),torch.as_tensor(b,device=device),u


def bases(x):
    """Positive definite response hypotheses, in units of tick and pitch."""
    dx,dy,dt=(x[:,None,:]-x[None,:,:]).transpose(2,0,1)
    r=np.hypot(dx,dy)
    lag=np.abs(dt)
    for f,l,theta,eta,speed in SPECS:
        d=r/l
        if f==0:z=np.exp(-.5*d*d)*(dt==0)
        elif f==1:z=np.exp(-.5*d*d-.003*lag)
        elif f==2:z=(1.+d)*np.exp(-d-.15*lag)
        elif f==3:z=j0(d)*np.cos(.15*dt)
        elif f==4:z=(.17*j0(.63*d)*np.cos(.5*dt)+.66*j0(d)*np.cos(.8*dt)
                    +.17*j0(1.48*d)*np.cos(1.36*dt))
        else:
            along=(dx*np.cos(theta)+dy*np.sin(theta))/l
            side=(-dx*np.sin(theta)+dy*np.cos(theta))/l
            s=along-speed*dt
            if f==5:
                # Stationary directional covariance of a transported derivative.
                z=(1.-s*s)*np.exp(-.5*(s*s+side*side)-.0005*lag)
            elif f==6:
                z=np.exp(-.5*(along**2+side**2))*np.cos(1.75*along)*np.cos(speed*dt)
            elif f==7:
                z=np.exp(-.5*(along**2+.055*side**2)-1.1*lag)
            else:
                z=np.exp(-.5*(s*s+.32*side*side)-.015*lag)*np.cos(1.9*s)
        yield z


def numeric(layout,device):
    a,d,u=diff(layout,device)
    m=u.shape[0]
    x=np.vstack((layout[a.cpu().numpy()],np.array([(i,j,0)for i,j in CORE])))
    v=np.zeros((m+16,len(x)))
    v[:m,:len(a)]=u
    v[m:,len(a):]=np.eye(16)-1./16.
    cov=np.stack(list(bases(x)))
    ids=np.arange(len(a))
    cov[:,ids,ids]+=np.asarray([s[3]for s in SPECS])[:,None]
    blocks=v@cov@v.T
    return a,d,u,.5*(blocks+blocks.transpose(0,2,1))


P=16


def spread(v):
    return v.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(0.)


class LinearBank:
    """Exact Gaussian conditional covariances for the finite bank."""
    def __init__(self,g,a,device):
        layout=design(g)[a] if a>=0 else design(g)[0,:27]
        i,j,d,c=numeric(layout,device)
        self.i=i
        self.j=j
        def ten(x):return torch.as_tensor(x,device=device,dtype=torch.double).contiguous()
        self.d=ten(d)
        self.m=m=len(d)
        self.full=ten(c)
        self.family=ten(np.eye(F)[[q[0]for q in SPECS]])
        self.lp=-(self.family@self.family.sum(0).log())
        self.spec=ten([[np.log(q[1]),np.log(q[3]),q[4]]for q in SPECS])
        w,l,mean,res=factor(c,m)
        self.prec=ten(w.reshape(-1,m).T)
        self.det=ten(l)
        self.coeff=ten(mean.reshape(-1,m).T)
        self.left=ten(np.trace(res,axis1=1,axis2=2)/16.)
        self.total=spread(self.full[:,-16:,-16:])
        assert self.left.min()>-1.e-10 and (self.left<=self.total+1.e-8).all()
        self.left=self.left.clamp_min(0.)
        if a>=0:
            _,_,mu,z=factor(c,P)
            self.future=ten(z)
            self.fore=ten(mu.reshape(-1,P).T)
            assert np.linalg.eigvalsh(z).min()>-1.e-8
            self.share=ten(c[:,:P,:P])
        else:assert m==P

    def contrasts(self,v):
        h=v[...,self.i].double()-v[...,self.j].double()
        return h@self.d.T

    def evidence(self,v):
        shape=v.shape[:-1]
        x=self.contrasts(v)
        length=x.square().sum(-1,True)
        scale=(x@self.prec).reshape(*shape,K,self.m).square().sum(-1)
        # Shared Jeffreys prior for an unknown positive amplitude.
        app=scale.clamp_min(1.e-60)
        score=-.5*(self.det+self.m*(app/(length.clamp_min(1.e-60))).log())
        score=score-score.amax(-1,True)
        score=torch.where(length>1.e-56,score,0.)
        means=(x@self.coeff).reshape(*shape,K,16)
        return x,score,means,scale/(self.m-2)


@lru_cache(None)
def bank(g,a,device):
    return LinearBank(g,a,device)


def rms(z):
    return z.square().mean(-1).clamp_min(1.e-60).sqrt()


def local(x,s):
    # Each term in this composite likelihood uses a distinct anchor. Divide
    # by the number of replicas rather than multiplying dependent densities.
    w=s.log_softmax(-1).clamp(min=-16.)
    z=w-w.amax(-1,True)
    return z.mean(1,True)


def context(g,past):
    pilot=bank(g,-1,past.device)
    return local(past,pilot.evidence(past[:,:,0,:27])[1])


def arguments(z,lp,h,tau=.58,weight=1.):
    logits=lp+tau*z+weight*h
    return logits.softmax(-1)


def median(v,bound,w):
    mean=(w[...,None]*v).sum(-2)
    for _ in range(4):
        cost=((v-mean[...,None,:]).square().mean(-1)+bound).clamp_min(1.e-60).sqrt()
        ww=w/cost
        ww=ww/ww.sum(-1,True).clamp_min(1.e-60)
        mean=(ww[...,None]*v).sum(-2)
    return mean


def decide(g,pil,h,weight=1.,tau=.58,details=False):
    """Affine Bayes actions under residual mixture, with a cost decomposition."""
    pilot=bank(g,-1,pil.device)
    x,s,v,scale=pilot.evidence(pil)
    w=arguments(s,pilot.lp,h,tau,weight)
    outcomes=[]
    for a in range(6):
        b=bank(g,a,pil.device)
        def response(sigma):
            xx=sigma[...,:-16,:-16]
            xy=sigma[...,:-16,-16:]
            yy=sigma[...,-16:,-16:]
            eye=torch.eye(xx.size(-1),device=xx.device,dtype=xx.dtype)
            unit=spread(xx).clamp_min(1.e-50)
            sol=torch.linalg.solve_ex(xx+eye*unit[...,None,None]*1.e-8,xy,check_errors=False)[0]
            return spread(yy-xy.transpose(-1,-2)@sol)
        d=b.future.size(-1)
        y=(x@b.fore).view(*x.shape[:-1],K,d)
        u=y-(w[...,None]*y).sum(-2,True)
        between=u.transpose(-1,-2)@(u*w[...,None])
        within=((w*scale)@b.future.flatten(1)).view(*x.shape[:-1],d,d)
        direct=(w*scale*b.left).sum(-1)
        total=response(within+between)
        rem=response(within)
        drift=spread(between[...,-16:,-16:])
        initial=spread(within[...,-16:,-16:])+drift
        bounds=(w*(scale*b.left).sqrt()).sum(-1)
        cost=torch.stack((total,direct,rem,drift,initial,bounds**2),-1)
        outcomes.append(cost)
    metrics=torch.stack(outcomes,-2)
    if details:return metrics,w
    return metrics[...,0].argmin(-1)


def apply(g,a,v,h,weight=1.,tau=.58):
    context0=bank(g,a,v.device)
    x,s,m,scale=context0.evidence(v)
    prob=arguments(s,context0.lp,h,tau,weight)
    var=scale*context0.left
    mean=median(m,var,prob)
    return mean,prob,m,var,x
