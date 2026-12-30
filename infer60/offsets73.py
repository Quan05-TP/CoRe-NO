"""Covariance completion from all observed increment pairs.

Every moment is computed within a single exterior history. The layout and
integer clock are the only supplied metadata. No arrays for the test domains.
"""
from functools import lru_cache
import numpy as np
import torch
from .grid68 import source_book
from . import transport72 as tr

W=128
assert W==tr.N


@lru_cache(None)
def address(g,device):
    points=source_book("Cavity",g)[0]
    lookup={tuple(q):i for i,q in enumerate(points)}
    s=[(j,lookup[x,y,t-1],x%W,y%W,t-1)for j,(x,y,t)in enumerate(points)
       if (x,y,t-1)in lookup]
    i,j,x,y,t=np.asarray(s).T
    # Best FFT throughput on modest allocations. Temporal support spans
    # 19 increments, with no cyclic pairing of the ends.
    ix=t*(W*W)+x*W+y
    assert len(set(ix))==len(ix)and t.min()==0 and t.max()==18
    count=np.bincount(t,minlength=19)
    mask=np.zeros(19*W*W)
    mask[ix]=1.
    mask=mask.reshape(19,W,W)
    a=np.fft.rfft2(mask)
    power=(a*a.conj()).sum(0)
    cross=(a[1:]*a[:-1].conj()).sum(0)
    density=np.fft.irfft2(np.stack([power,cross])).round()
    assert density[0,0,0]==len(i)and density.min()==0
    # A fourth-order flat taper avoids the artificial derivative of an
    # exponential mask at the origin. PSD is enforced separately below.
    ds=np.fft.fftfreq(W)*W
    rad=ds[:,None]**2+ds[None,:]**2
    gate=np.exp(-.5*(rad/34.**2)**2)
    make=lambda z:torch.as_tensor(z,device=device)
    return tuple(map(make,(i,j,t,ix,count,density,gate,rad)))


def raw(h,g,omit=False):
    i,j,t,ix,count,freq,gate,rad=address(g,h.device)
    b=len(h)
    v=h[:,i].double()-h[:,j].double()
    bias=v.new_zeros((b,19)).scatter_add_(1,t.expand(b,-1),v)/count
    level=v-bias[:,t]
    scale=level.square().mean(1,True).clamp_min(1.e-48).sqrt()
    z=level/scale
    # Sparse scatter and cross correlation sum over every repeated pair.
    v0=z.new_zeros((len(z),19*W*W))
    v0[:,ix]=z
    coeff=torch.fft.rfft2(v0.view(b,19,W,W))
    p=coeff.abs().square().sum(1)
    q=(coeff[:,1:]*coeff[:,:-1].conj()).sum(1)
    if omit:q=q*0.
    ab=torch.fft.irfft2(torch.stack((p,q),1))
    return ab,freq,gate,rad,scale


def reconstruct(values,mode="Full"):
    ab,freq,gate,r2,scale=values
    # Homogeneous increment covariance from a heterogeneous mask.
    z=ab/freq.clamp_min(1.)
    prior=z[:,0,0,0]
    if mode=="Diagonal":
        z=z*0.
        z[:,0,0,0]=prior
    elif mode=="Space":z=torch.stack((z[:,0],z[:,1]*0.),1)
    elif mode=="Reverse":z=torch.stack((z[:,0],z[:,1].flip((-1,-2)).roll((1,1),(-1,-2))),1)
    if mode=="Flat":
        return project(ab*gate/freq[:,0:1,0:1].clamp_min(1.))
    window=gate*(freq/(freq+10.))
    target=z*window
    cov=project(target)
    for _ in range(4 if mode!="Once" else 0):
        weight=(freq/(freq+80.))*gate
        cov=project(.97*cov+weight*(target-cov))
    return cov


def project(target):
    # Orthogonal projection onto the PSD two-time stationary block:
    # [[p,conj(q)],[q,p]]. Positivity iff p >= |q|.
    f=torch.fft.rfft2(target)
    p,q=f[:,0].real,f[:,1]
    w=q.abs().clamp_min(1.e-28)
    a=torch.where(p>=w,p,((p+w)*.5).clamp_min(0.))
    b=q*(a/w).clamp_max(1.)
    z=torch.fft.irfft2(torch.stack((a,b),1))
    return z


def conditional(h,g,mode="Full"):
    x=reconstruct(raw(h,g),mode)
    if mode=="Symmetric":
        k=x[:,1]
        x=torch.stack((x[:,0],.5*(k+k.flip((-2,-1)).roll((1,1),(-2,-1)))),1)
    return x/x[:,0:1,:1,:1].clamp_min(1.e-10)


def current(m,g,a,v,ridge=.032):
    w,score,remain=tr.operator(m,g,a,ridge)
    return tr.apply(v,w,g,a),score,remain
