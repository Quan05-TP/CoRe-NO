"""Transport along a coherent column embedded in small-scale turbulence.

Circulation can carry anomalies preferentially in one direction after
a common stationary temperature profile is removed. Share a large-scale
vertical displacement between observed slices and an unsensed interior,
with a different time scale and length in the transverse direction.
Marginalize axis, orientation, displacement, correlation scale, fluctuation
amplitude and the importance of non-advected small-scale disturbances.
"""
import numpy as np
import torch
from . import physics, plume


def families(mode,locked=False):
    site,change=physics.graph(mode)
    n=len(change)
    dx,dy,t=(site[:n,None,:]-site[None,:,:]).transpose(2,0,1)
    err=change@change.T*.5
    for axis,(x,y) in enumerate(((dx,dy),(dy,dx))):
        for half in (1.25,2.4,4.8,8.):
            for length in (2.8,5.5,11.):
                for step in (.17,.51,1.25,2.75):
                    for direction in (-1.,1.):
                        for drift in (-.27,0.,.27):
                            def covariance(lag):
                                width=half
                                elapsed=step*lag
                                along=y-direction*elapsed
                                across=x-drift*elapsed
                                q=np.exp(-.5*((along/length)**2+(across/width)**2+(.26*elapsed/length)**2))
                                big=q*np.cos(1.21*across/width)
                                delta=elapsed*(1. if locked else .25)
                                a=x-drift*delta
                                b=y-direction*delta
                                r=1./(.55*half+.65)
                                fine=np.exp(-.5*((a*r)**2+(.68*b*r)**2+(.41*elapsed)**2))
                                return big,fine
                            d,f=(2.*v0-v1-v2 for v0,v1,v2 in zip(
                                covariance(t),covariance(t-1.),covariance(t+1.)))
                            d/=d[0,0]
                            f/=f[0,0]
                            for mix in (.05,.32,.79):
                                c=(1.-mix)*d+mix*f
                                for level in (.003,.21):
                                    cov=c[:,:n]+level*err+np.eye(n)*1.e-6
                                    l=np.linalg.cholesky(cov)
                                    w=np.linalg.solve(l,np.eye(n))
                                    p=w.T@w
                                    ld=2.*np.log(l.diagonal()).sum()
                                    yield (axis,half,length,direction*step,drift,mix,level),p,ld,p@c[:,n:]


def build(mode,device,locked=False):
    return plume.matrices(mode,device,families(mode,locked))
