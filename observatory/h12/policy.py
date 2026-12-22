"""Choose a station history block to resolve signed center motion, from pilots only."""
from functools import lru_cache
import math
import numpy as np
from observatory import design
from observatory.h11 import policy as old

ARMS = ("Active", "Geometry", "Fixed", "Random", "H11")
NAMES = old.NAMES + ("Base", "Joint")
SEED = old.SEED
SWITCH = 1.e-4
# Frozen offline designs generated in observatory.h11.rescue.run.
EXTRA = np.asarray([[(15,9),(9,16),(4,8),(15,12),(9,4)],
                    [(9,16),(15,12),(16,12),(3,7),(3,10)]],dtype=np.int64)


def _modes():
    axis=np.cos(np.pi*np.outer(np.arange(4)+.5,np.arange(4))/4)
    axis/=np.linalg.norm(axis,axis=0)
    return np.kron(axis,axis)


@lru_cache(maxsize=1)
def _bank():
    first,layouts,extra,pilot,ext,complete=old._bank()
    table,noise=old._table()
    more=[]
    for add in EXTRA:
        xy=np.vstack((first,add))
        more.append(design._check(xy[np.argsort(xy@[20,1])]))
    layouts=np.concatenate((layouts,more))
    extra=np.concatenate((extra,EXTRA))
    _,base=old._initial(table,noise,first)
    ext=ext+[old._extension(table,noise,pilot,base,v) for v in EXTRA]
    complete=complete+[old._initial(table,noise,xy)[0] for xy in more]
    _,_,_,_,ad=base
    # Conditional center change covariance under a flat common level.
    u=np.column_stack((old.CENTER,np.full(16,2)))
    dd=old._response(table,u)-old._response(table,u-[0,0,1])
    dd-=ad.transpose(0,2,1)@pilot[2]
    rot=_modes()
    var=np.diagonal(rot.T@dd@rot,axis1=-2,axis2=-1)
    if np.min(var)<=0 or len(np.unique(layouts,axis=0))!=len(NAMES):
        raise ValueError("invalid prior")
    for v in (layouts,extra):
        v.setflags(write=False)
    return first,layouts,extra,pilot,ext,complete,var


def _sign(mean,variance):
    """Normal sign mean and its derivative with respect to the mean."""
    a=mean/np.sqrt(2*variance)
    sign=np.fromiter(map(math.erf,a.ravel()),float,count=a.size).reshape(a.shape)
    slope=np.sqrt(2/(np.pi*variance))*np.exp(-a*a)
    return sign,slope


def _score(z,pilot,extensions,var):
    # Evaluate the best affine update of sign in each orthogonal direction.
    z,w,s,d=old._evidence(z,pilot)
    rot=_modes()
    mu=d@rot
    variance=s[...,None]*var
    sign,slope=_sign(mu,variance)
    sign-=(w[...,None]*sign).sum(1,keepdims=True)
    energy=(w[...,None]*(variance+mu**2)).sum(1)
    energy/=energy.sum(1,keepdims=True)
    result=[]
    for coeff,bb,bd in extensions:
        b=(z@coeff).transpose(1,0,2)
        b-=(w[...,None]*b).sum(1,keepdims=True)
        left=(b*w[...,None]).transpose(0,2,1)
        v=old._within(w*s,bb)+left@b
        cross=np.einsum('nlm,lim->nim',(w*s)[...,None]*slope,bd@rot)+left@sign
        gain=old._gain(v,cross*np.sqrt(energy[:,None]))
        result.append(gain)
    return np.column_stack(result)


class Policy(old.Policy):
    def __init__(self,risks):
        self.first,self.layouts,self.extra,self._pilot,self._extensions,_,self._var=_bank()
        self.risks=np.asarray(risks,dtype=float)
        if self.risks.shape!=(len(NAMES),) or not np.isfinite(self.risks).all():
            raise ValueError("invalid fixed risks")
        self.fixed=int(self.risks.argmin())
        self.previous=old.Policy(self.risks[:len(old.NAMES)])

    def scores(self,first):
        x=old._valid(first).astype(float)
        if not len(x):
            return np.empty((0,len(NAMES)))
        x-=x.mean((1,2),keepdims=True)
        rms=np.sqrt(np.mean(x*x,(1,2),keepdims=True))
        x/=np.where(rms>0,rms,1.)
        out=np.concatenate([_score(x[j:j+64],self._pilot,self._extensions,self._var)
                            for j in range(0,len(x),64)])
        # Do not switch from the fixed layout for a negligible advantage.
        out[np.ptp(x,axis=1).max(1)<1.e-8]=0.
        out[:,self.fixed]+=SWITCH
        return out

    def select(self,first,arm):
        first=old._valid(first)
        if arm=="H11":
            return self.previous.select(first,"Active")
        if arm=="Active":
            return self.scores(first).argmax(1)
        return super().select(first,arm)


def fit(x,y,domains):
    x=np.asarray(x)
    ids=design._domains(domains,len(x))
    truth=design._center(y,len(x))
    _,layouts,_,_,_,complete,_=_bank()
    risks=[]
    for xy,params in zip(layouts,complete):
        pred=old._prediction(design.read(x,xy),params)
        err=np.mean((pred-truth)**2,1)
        energy=np.mean(truth**2,1)
        risks.append(np.mean([err[ids==i].mean()/max(1.e-20,energy[ids==i].mean())
                              for i in np.unique(ids)]))
    return Policy(risks)
