"""Calibrate how much of a proposed update is supported by observed data.

For vectors a and y, the event ||y-a||<||y|| is the scalar halfspace
2 <a,y> > <a,a>. Use an estimated direction only if it was fixed
before fitting these decision targets. Score error in RMS units.
"""
import numpy as np
from . import utility as U

def projection(a,y):
    z=(a*a).mean(1)
    return (a*y).mean(1)/z.clip(1.e-20)

def utility(a,y):
    return (U.rms(y)-U.rms(y-a))/U.rms(a).clip(1.e-10)

def moments(a,y):
    gain=np.clip(utility(a,y),-1.,1.)
    w=projection(a,y)
    # Joint bounded statistics suffice for one-sided lower bounds.
    return np.column_stack([gain,gain*gain,gain>0,w.clip(-5.,5.)])

def cantelli(mu,var):
    return np.where(mu>0,mu**2/(var.clip(0)+mu**2).clip(1.e-20),0.)

def support(mu,var):
    # For g in [-1,1], g^2 <= 2*I{g>0}-g. The larger of the two
    # bounds on P(g>0) is sharp for any feasible pair of moments.
    return np.maximum(cantelli(mu,var),.5*(mu**2+var+mu))

def admissible(mean,second):
    m=np.clip(mean,-1.,1.)
    return m,np.clip(second,m*m,1.)

def bounds(mean,second):
    m,s=admissible(mean,second)
    var=s-m**2
    lower=support(m,var)
    upper=1.-support(-m,var)
    return lower.clip(0.,1.),upper.clip(0.,1.)
