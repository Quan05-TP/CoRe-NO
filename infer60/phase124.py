"""Conditional transport of observed *innovations* with two separate clocks.

Accumulate odd/even quadrature across co-located short differences and
between-window contrasts. Solve for their signed effect on each spatial
scale after regressing the temporal features on observed increments.
"""
from functools import lru_cache
import numpy as np
import torch
from . import propagation93 as pr,generator81 as gen,layout74 as geom
from .design80 import ctr,rms

EPS=1.e-60
MIX=("LagFit","Local","Across","NoOrder","Opposed","NoOdd","Full","Transport")
ARMS=tuple(m+"_"+p for m in MIX for p in ("Signed","Reverse","Omit","Marginal"))
INFO=("agreement","coverage","short","long","even","spread","density","velocity",
      "lever","order","clock","decay","tilt","imbalance","energy")
T=lambda x:x.transpose(-2,-1)


def ratio(x,axis=-2):
    z=x.abs().square()
    return z.sum(axis).clamp_min(EPS)


def moment(x,y):
    a=(x.conj()*y).sum(-2)
    b=(ratio(x)*ratio(y)).sqrt()
    return a/b.clamp_min(EPS)


def rolled(A,d,perm=None):
    x=A.unflatten(-2,(-1,5))
    if perm is not None:x=x.index_select(-2,perm)
    # Weighted midpoint differences divided by the lag. A five-frame
    # change and a local derivative have potentially very different SNR.
    u=x[...,:-d,:].flatten(-3,-2)
    v=x[...,d:,:].flatten(-3,-2)
    return moment(v+u,v-u),moment(u,v)


def grade(z,wts):
    return (z*wts).sum(-1)


def choose(A,B,k,basis):
    # Conditional correlation, not a claim of exact reconstruction of
    # Fourier coefficients from a non-uniform array.
    short=moment(A,B)
    c1,r1=rolled(A,1)
    c2,r2=rolled(A,2)
    c3,r3=rolled(A,3)
    order=torch.tensor([0,3,1,4,2],device=A.device)
    mixed=rolled(A,1,order)[0].imag
    interval=(ratio(B)/ratio(A)).sqrt()
    rate=2.*torch.atan(short.imag*interval*.5)
    # Remove the alias sign associated to the 5d-step temporal
    # difference using only the *absolute* short phase estimate.
    lam=[]
    responses=[]
    fit=[]
    for d,q,r in ((1,c1,r1),(2,c2,r2),(3,c3,r3)):
        a=rate*(5.*d)
        b=a.sin().abs()
        h=(r.abs()*b+.05)*(.46+.54*q.imag.abs())/(d**.5)
        signed=q.imag*torch.where(a.abs().sin()<0.,-1.,1.)
        lam.append(h)
        responses.append(signed)
        fit.append(r.real*a.cos()+r.imag*a.sin())
    w=torch.stack(lam,-2)
    z=w/(w.sum(-2,True)+.15)
    long=(torch.stack(responses,-2)*z).sum(-2)
    coherent=(torch.stack(fit,-2)*z).sum(-2)
    mag=(short.imag.abs()+long.abs())*.5
    fail=(short.imag-long).abs()
    # Joint fit over neighborhoods of *wave vectors*, including
    # conjugates, but no direction or speed shared by all frequencies.
    fitweight=(k["m"]*k["d"]).sqrt()
    observed=fitweight*(.13+.87*(k["p"]*k["q"]).clamp_min(0.).sqrt())
    support=observed/observed.sum(-1,True).clamp_min(EPS)
    sign=(support*short.imag)@basis[1]
    norm=(support@basis[0]).clamp_min(EPS)
    consensus=sign/norm
    conf=(.35+.65*coherent.clamp(0.,1.))*(1.-.65*fail.clamp(0.,1.))
    learned=(.46*short.imag+.34*long+.20*consensus)
    actual=torch.stack((conf*learned,short.imag,long,mixed,.5*(short.imag-long),
                        0.*long,learned,consensus),-2)
    # Cap the modulus before building a PSD joint two-field covariance.
    even=(short.real*.7).clamp(-.92,.92)
    weight=(1.-even.square()).sqrt()[:,None]
    signed=actual.clamp(-.985,.985)*weight
    r=support
    info=[coherent,(k["p"]*k["q"]).clamp_min(0.).sqrt(),short.imag.abs(),long.abs(),
        even.abs(),fail,norm,rate.abs(),consensus.abs(),(short.imag*long),r1.abs(),
        r2.abs(),mixed.abs(),mag,interval.clamp_max(15.)]
    meta=torch.stack([grade(v,r)for v in info],-1)
    return even,signed,meta


@lru_cache(None)
def smooth(g,device):
    b=pr.bank(g,device)
    k=b.k
    # Reflecting both wavevector and orientation changes the sign of
    # the quadrature. Include both representatives of every pair.
    rad=b.r
    w=(rad[:,None]*rad[None,:]).clamp_min(.0001)
    conv=lambda x:(-.5*x.square().sum(-1)/(.39**2*w)).exp()
    pos=conv(k[:,None]-k[None,:])
    neg=conv(k[:,None]+k[None,:])
    return pos+neg,pos-neg


def fit(h,g):
    bank=pr.bank(g,h.device)
    mid,inc=gen.moments(h,g)
    mid,inc=ctr(mid),ctr(inc)
    m,n=bank.spectrum(mid)
    d,e=bank.spectrum(inc)
    A,p=bank.expand(mid,m,n)
    B,q=bank.expand(inc,d,e)
    k=dict(m=m,d=d,p=p,q=q)
    even,signed,stats=choose(A,B,k,smooth(g,h.device))
    return m,n,d,e,even,signed,stats


def apply(fit,q,g):
    b=pr.bank(g,q.device)
    m,n,d,e,even,signed,stats=fit
    a,y=gen.packet(q,g)
    ma,dy=ctr(a)@b.q,ctr(y)@b.q
    count=len(q)
    def mat(w,C):return (w@C).unflatten(-1,(-1,32))
    # b.sin is -imag(A_i conj A_j), corresponding to a response
    # coefficient at the left index times a conjugate midpoint.
    amp=(m*d).sqrt()
    def cov(c,s):return mat(amp*even,c)[:,None]+mat(amp[:,None]*signed,s)
    def flip(c,s):return mat(amp*even,c)[:,None]-mat(amp[:,None]*signed,s)
    observed=torch.stack((cov(b.cos,b.sin),flip(b.cos,b.sin)),2)
    target=torch.stack((cov(b.tcos,b.tsin),flip(b.tcos,b.tsin)),2)
    C=mat(d,b.tcos)
    gram=mat(d,b.cos)+(e+.0005)[:,None,None]*b.I
    smooth0=mat(m,b.cos)+(n+.0005)[:,None,None]*b.I
    inv=pr.ice(gram)
    W=C@inv
    residual=T(observed)@inv[:,None,None]
    signal=smooth0[:,None,None]-residual@observed
    R=(target-W[:,None,None]@observed)@pr.ice(signal)
    scale=rms(dy)/rms(ma)
    direct=ma*scale[...,None]
    pred=lambda z,x:torch.einsum("bcpij,btj->btcpi",z,x)
    prior=torch.einsum("bij,btj->bti",W,dy)
    forecast=prior[:,:,None,None]+pred(R,direct)-pred(R@residual,dy)
    spatial=prior[:,:,None].expand(-1,-1,len(MIX),-1)
    all0=torch.stack((forecast[:,:,:,0],forecast[:,:,:,1],
                      forecast.mean(-2),spatial),3).flatten(2,3)
    p=ctr(all0)
    p=p*(1.65*rms(ctr(y))[...,None]/rms(p)).clamp_max(1.)[...,None]
    assert p.shape==(count,q.size(1),len(ARMS),16)
    assert p.isfinite().all()and stats.isfinite().all()
    return p,stats


def estimate(h,q,g,batch=12):
    return tuple(map(torch.cat,zip(*(apply(fit(x,g),y,g)for x,y in zip(h.split(batch),q.split(batch))))))
