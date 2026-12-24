"""Prospective probability of raw improvement on independent source simulations.

Detect an event in the central 4 by 4 cells jointly, then in each of
the four 2 by 2 quadrants. A binary event means a strict improvement
over persistence. Calibration never sees target rows. Source support
is an extrapolation diagnostic, with no claim of exchangeability.
"""
import torch
from continuum25 import calibrate as C


def features(x,p,q,mode,notes):
    # Remove offset and scale from all exterior contrasts. Align training
    # and deployment reports by the observed temporal variation.
    a=x.double()
    z=a-a.mean(1,keepdim=True)
    s=C.rms(z).clamp_min(1.e-20)
    z=z/s[:,None]
    parts=[]
    for pair in C.pairs(mode):
        i,j=torch.as_tensor(pair,device=z.device).T
        g,h=z[:,i],z[:,j]
        diff=C.rms(g-h)
        parts.append(diff.clamp_min(1.e-8).log())
        parts.append((g*h).mean(1)/(C.rms(g)*C.rms(h)).clamp_min(1.e-10))
    rate=parts[0].exp()
    v=p.double()/s[:,None]
    t=C.rms(v).clamp_min(1.e-10)
    energy=v.square().reshape(-1,2,2,2,2).mean((2,4)).flatten(1)
    shape=energy.sqrt()/t[:,None]
    exterior=torch.stack(parts,1)
    u=torch.stack((t.log(),t.log()-rate.log(),v.mean(1)/t,
                   v.abs().amax(1)/t),1)
    signal=[exterior,u,shape,q[:,:5].double()]
    if notes is not None:
        # Competing means and physical-law evidence from *this* trace.
        base,alt=notes[:,16:32],notes[:,32:48]
        scale=s*rate
        diff=C.rms(base-alt)/scale
        strength=C.rms(base)/scale
        evidence=notes[:,64:68]
        signal.extend([evidence,notes[:,72:77],
                       torch.stack((diff.log1p(),strength.log1p(),
                                    (base*alt).mean(1)/(C.rms(base)*C.rms(alt)).clamp_min(1.e-28)),1)])
    return torch.cat(signal,1),exterior


def fit(x,p,q,y,mode,notes):
    v,w=features(x,p,q,mode,notes)
    label=C.skill_event(p.double(),y.double())
    return C.logistic(v,label),C.support(w),label.mean(0)


def tell(law,x,p,q,mode,notes):
    v,w=features(x,p,q,mode,notes)
    clf,coverage,freq=law
    prob=C.success(v,clf)
    _,known=C.distance(w,coverage)
    shade=.5+known[:,None]*(prob-.5)
    possible=C.skill_event(p.double(),p.double())
    return prob*possible,shade*possible,known,freq
