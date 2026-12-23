"""Learn a common propagator with a signed coordinate at every depth.

Use externally referenced circular and nested spatial coordinates. At each
observed edge the two quadratures are an ordered, signed pair. Deep
quadratures are encoded by increments *from the edge*, with the edge used
as a nonzero phase origin. A similarly referenced telescoping set of
physical averages supplies the thermal coordinates. Derive every coordinate
from one consistent predicted field. Keep the base reader and
number of output coefficients unchanged across controls.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from observatory.h22 import bank, sector, balance, relay, reveals
from observatory.h15.source import norm,rms
from observatory.h15 import operator
from . import transport as T
from . import evidence as E

RULES=("Origin","Backdrop","Parent","Frequency","Nested","WrongSide",
       "Signed","Raised","Scalar","SharedPath","OnlyGain","Censored","Empty")


@lru_cache(None)
def geometry(mode):
    # A relative time coordinate is measured at each available station.
    # Linear and quadratic terms are computed on *its own* actual clock.
    grid=bank.geometry(mode)[0]
    loc=np.unique(grid[:,:2],axis=0)
    v=[]
    acc=[]
    for u in loc:
        take=np.flatnonzero(np.all(grid[:,:2]==u,axis=1))
        t=grid[take,2].astype(float)
        if len(t)<2:raise ValueError("time stencil")
        dt=np.zeros(75)
        dv=np.zeros(75)
        dt[take[t==0]]=1.
        dt[take[t==-1]]=-1.
        if len(t)>=3:
            k=np.argsort(-t)[:3]
            # Difference of mean time derivatives on the two intervals.
            delta=(-t[k[2]]-1.)
            if delta<=0:raise ValueError("clock")
            dv[take[k]]=np.array([1.,-1.-1./delta,1./delta])*2./(-t[k[2]])
        v.append(dt)
        acc.append(dv)
    # Receiver rays and nearby observed points in physical coordinates.
    aperture=relay.apertures("cpu").numpy()
    sites=np.stack(np.unravel_index(aperture,(10,10)),-1)+5
    r=sites[:,0]+(sites[:,0]-sites[:,1])
    # Stations on the same face only.
    d=((r[:,None,:]-loc[None,:,:])**2).sum(2)
    weight=np.exp(-d*.46)*(d<26)
    if weight.sum(1).min()<=0:raise ValueError("orphan")
    P=weight/weight.sum(1,keepdims=True)
    vel=P@np.array(v)
    accel=P@np.array(acc)
    # True phase is not observable here. Use an explicit ordered proxy
    # that changes with both the velocity and curvature of a local trace.
    basis=np.stack((vel,accel),2)
    roi,ring=relay.regions("cpu")
    return basis,aperture,roi.numpy(),ring.numpy()


def setup(mode):
    a,b,c,d=geometry(mode)
    idx=np.random.default_rng(6291).permutation(16)
    return dict(clock=torch.tensor(a.reshape(16,-1,2).transpose(1,0,2).reshape(75,-1)).float(),
            rays=torch.tensor(b),levels=torch.tensor(c).float(),rings=torch.tensor(d).float(),
            wrong=torch.as_tensor(idx,dtype=torch.long))


def time_coordinates(f):
    # The four consecutive intervals have centers -1.5,-.5,.5,1.5.
    # These two numbers are the signed Fourier coefficients at period 4.
    q=f.reshape(len(f),5,100)
    re=.5*(q[:,1]-q[:,3])
    im=.5*(q[:,4]-q[:,2])
    return torch.stack((re,im),-1)


def product(x,y):
    # conj(x)*y. Keep an explicit last axis to avoid complex autograd.
    r,j=x.unbind(-1)
    a,b=y.unbind(-1)
    return torch.stack((r*a+j*b,r*b-j*a),-1)


def exterior(z,m):
    a=(z@m.clock).view(len(z),16,2)
    if m.variant=="WrongSide":a=a.index_select(1,m.wrong)
    # In very quiet regions retain a weak reference rather than relying
    # entirely on an ill-determined phase. All magnitude weights are known.
    s=(a*a).sum(-1,keepdim=True)
    ref=.09*s.mean(1,keepdim=True)+1.e-7
    return a/(ref+s).sqrt()


def components(f,m,ref):
    q=f.reshape(len(f),5,100)
    a=time_coordinates(f)[:,m.rays]
    # Locally aligned phase of every signed ray, and adjacent differences.
    oriented=product(ref[:,:,None,:],a)
    # No extra channel, future observation or latent sign used below.
    phase=torch.cat((oriented[:,:,:1],oriented[:,:,1:]-oriented[:,:,:-1],oriented[:,:,-1:]),2)
    mean=q@m.levels
    ring=q@m.rings
    # Differences of signed physical means at fixed times. Retain the
    # coarse and fine means as anchors, and the sign of exchange in time.
    contrast=mean[:,:,1:]-ring[:,:,:4]
    motion=contrast[:,2:]-contrast[:,1:-1]
    levels=torch.cat((mean[:,:,[0,3]],contrast),2)
    return a,phase,levels,motion


def secure(a,v,floor=.055):
    # Positive scaling never turns a negative phase into a positive one.
    return (a.square().mean(1,keepdim=True)+floor**2*v.square()+1.e-9).sqrt()


def signed_score(guess,truth,reference,mode):
    # Split into reference-aligned parallel and transverse coordinates.
    # A different cost for the two components preserves the reference.
    # An isotropic squared norm alone would cancel every phase rotation.
    b=guess.shape[0]
    u=reference.reshape(b,1,1)
    def err(x,y):
        s=.18*torch.sqrt((u+.000004).clamp(.00003,.9))+.12*u
        return (rms(x-y)/(s+rms(y))).mean()
    a,t=guess.transpose(1,2).flatten(2),truth.transpose(1,2).flatten(2)
    # Score across the 16 transverse rays on each normal plane. The first
    # arrival, successive steps and the deepest response all matter.
    if mode=="Scalar":return err(a,t)
    p=a.view(b,a.shape[1],16,2)
    q=t.view_as(p)
    return .63*err(p[...,0],q[...,0])+.37*err(p[...,1],q[...,1])


def rule(gold,pred,v,z,m):
    ref=exterior(z,m)
    a,phase,level,drift=components(pred,m,ref)
    b,target,mean,flux=components(gold,m,ref)
    cross=product(a[:,:,:1],a[:,:,1:])
    truth=product(b[:,:,:1],b[:,:,1:])
    def energy(t):
        u=t.flatten(1)
        return u/secure(u,v)
    pair=rms(energy(cross)-energy(truth)).mean()
    band=signed_score(phase,target,v,m.variant)
    error=reveals.joint_error
    scope=error(level,mean,v[:,None])+.33*error(drift,flux,v[:,None])
    return band,pair,scope


class Reader(sector.Model):
    def __init__(self,mode,data,kind="Origin",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        super().__init__(mode,data["fit"],"Sector",h,k,depth)
        self.mode=mode
        self.variant=kind
        del self.map
        operator.register(self,setup(mode))
        self.out=nn.Linear(4*h,500)
        self.out.weight.data.mul_(.12)
        self.out.bias.data.zero_()
        operator.register(self,E.make(mode,data["fit"]))
        self.gains=nn.Sequential(nn.Linear(52+16,64),nn.SiLU(),nn.Linear(64,10))
        self.gains[-1].weight.data.mul_(.16)
        self.gains[-1].bias.data.zero_()
        self.cert=nn.Sequential(nn.Linear(52+2*h+16+6,96),nn.SiLU(),nn.Linear(96,12))
        # Geometry is used in the loss and gain decision only. The solution
        # is a single-valued field, shared by every derived coordinate.
    def estimate(self,z):
        x,info,rate=self.coordinates(z)
        p,a,b=self.routing(info)
        h=sector.lifted(x,2.*a)
        for layer in self.layers:h=torch.cat((layer(h[:,:8]),layer(h[:,8:])),1)
        coarse=self.out(balance.lift(h,b))
        f=T.deorient(coarse,self.order,self.sign,p)*rate
        mass=E.beliefs(z,self)[0]
        tags=torch.cat((info,mass),1)
        logits=self.gains(tags)
        state=f.view(len(z),5,100)
        mean=state.mean(-1)
        scale=(logits.view(len(z),5,2).tanh()*.48).exp()
        if self.variant in ("Parent","Origin","Frequency","Nested","WrongSide","Scalar","Signed","Empty"):
            scale=scale*0.+1.
        if self.variant=="SharedPath":scale=scale.mean(1,keepdim=True).expand_as(scale)
        adjusted=(mean*scale[:,:,0])[:,:,None]+(state-mean[:,:,None])*scale[:,:,1,None]
        pred=adjusted.flatten(1)
        target=pred[:,self.central]
        context=torch.cat((tags,h.mean(1),h.square().mean(1).clamp_min(1.e-8).sqrt(),p,rate,
             target.mean(1,keepdim=True)/rate,rms(target)/rate,scale[:,-1]),1)
        return pred,self.cert(context.detach())
    def read(self,z):return self.estimate(z)[0]


def other(early,v,truth):
    # A hindsight diagnostic on fixed interventions. Bound excess risk
    # divided by the size of the action change using the triangle inequality.
    def risk(a):return rms(truth-a)
    def benefit(b):
        delta=rms(v-b).clamp_min(1.e-8)
        return ((risk(b)-risk(v))/delta).clamp(-1.,1.)
    level=v.mean(1,keepdim=True).expand_as(v)
    detail=v-level
    zero=torch.zeros_like(v)
    coarse=early.mean(1,keepdim=True).expand_as(early)
    return torch.cat([benefit(x) for x in (zero,level,detail,-level+detail,coarse,early)],1)


def loss(m,z,y,n):
    v,cert=m.estimate(z)
    r=rms(z[:,:8]-z[:,8:16])
    err=reveals.joint_error
    a=v[:,m.central]
    t=y[:,:16]
    total=err(a,t,r)
    f=v[-n:].reshape(n,5,100)
    target=y[-n:,16:516].reshape_as(f)
    total=total+.29*err(f,target,r[-n:,None])+.0725*err(f[:,2:]-f[:,1:-1],target[:,2:]-target[:,1:-1],r[-n:,None])
    aux=other(v.detach().view(len(z),5,100)[:,-2,m.central-400],a.detach(),t)
    total=total+.028*((cert[:,:6]-aux).square().mean()+
        nn.functional.binary_cross_entropy_with_logits(cert[:,6:],(aux>0.).float()))
    if m.variant in ("Parent","OnlyGain"):return total
    phase,pair,scale=rule(target,f,r[-n:],z[-n:],m)
    if m.variant=="Frequency":return total+.32*phase
    if m.variant=="Nested":return total+.32*scale
    if m.variant=="Empty":return total+.025*pair
    if m.variant=="Signed":return total+.18*phase+.18*scale
    if m.variant=="Raised":return total+.32*phase+.32*scale+.024*pair
    if m.variant=="Censored":
        total=total+.24*err(a-a.mean(-1,keepdim=True),t-t.mean(-1,keepdim=True),r)
    return total+.13*phase+.15*scale+.018*pair
