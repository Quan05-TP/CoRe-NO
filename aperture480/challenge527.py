"""Untuned stressors added after candidate development, before opening labels.

Interpret as effective measurement-channel mismatch. These perturbations do
not model distributed tissue dynamics. Only paired blind examples use them.
"""
import math,torch
from profiles512 import REGIMES,SALT,sample

EXTRA=('dispersive','adjacent')
CONDITIONS=REGIMES+EXTRA

def perturb(y,ids,kind,salt):
    if kind in REGIMES:return sample(y,ids,kind,salt)
    assert kind in EXTRA and salt==SALT['test']
    # Independent pseudorandom streams indexed by shared simulation id.
    g=torch.Generator(device=y.device).manual_seed(salt+44901+7919*EXTRA.index(kind))
    z=torch.randn(5000,4,32,device=y.device,generator=g).clamp(-2.5,2.5)[ids]
    omega=torch.arange(y.shape[2],device=y.device)*(-2.*math.pi/2030.)
    if kind=='dispersive':
        # Transfer with a cubic phase departure. Low-frequency alignment
        # may fit the first-order shift but cannot remove the higher order.
        t=1.35*z[:,0]
        cubic=.68*z[:,1]+.55*z[:,2,:1]
        phase=t[:,:,None]*omega+cubic[:,:,None]*omega.pow(3)
        return y*torch.polar(torch.ones_like(phase),phase)
    # Coupling in recorded channel order, without wrapping the endpoints.
    side=y.clone()
    side[:,1:]=y[:,:-1]
    side[:,0]=y[:,1]
    w=.04+.18*z[:,0].sigmoid()
    phase=(3.+1.5*z[:,1,None,:].transpose(1,2))*omega
    return (1.-w[:,:,None])*y+torch.polar(w[:,:,None].expand_as(phase),phase)*side
