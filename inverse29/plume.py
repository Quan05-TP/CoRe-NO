"""Advection hypotheses with coherent and short-range motion.

The observable is a sparse set of scalar values. Take temporal
differences at the same sites to remove arbitrary stationary backgrounds.
For unknown transport velocity, compare motion hypotheses on this quotient.
Each hypothesis moves a plume and a broader field with different speeds
and lifetimes. We condition on exact increments of the covariance of the
underlying field, not a copy of its spatial kernel on the derivatives.
"""
import numpy as np
import torch
from . import physics
from transport28 import ambiguity as A


def families(mode,ratio=.53):
    site,change=physics.graph(mode)
    n=len(change)
    # Difference intervals all share one time step. For a joint stationary
    # kernel the increment covariance is 2 C(h) - C(h+1) - C(h-1).
    dx,dy,t=(site[:n,None,:]-site[None,:,:]).transpose(2,0,1)
    err=change@change.T*.5
    for axis,(x,y) in enumerate(((dx,dy),(dy,dx))):
        for wide in (1.,2.8):
            for length in (1.05,2.1,3.8):
                for step in (.055,.24,.72,1.55):
                    for theta in np.arange(8)*np.pi*.25:
                        u,v=step*np.cos(theta),step*np.sin(theta)
                        def covariance(lag):
                            # Displacements measured in bin units.
                            a=x-u*lag
                            b=y-v*lag
                            delta=step*lag
                            lsq=length**2
                            short=np.exp(-.5*((a*a+(b/wide)**2)/lsq+(.41*delta/length)**2))
                            aa=x-ratio*u*lag
                            bb=y-ratio*v*lag
                            r=aa*aa+(bb/wide)**2
                            big=np.exp(-.5*(r/(12.*lsq)+(.13*delta/length)**2))
                            return short,big
                        center=covariance(t)
                        prev=covariance(t-1.)
                        following=covariance(t+1.)
                        d,f=(2.*v0-v1-v2 for v0,v1,v2 in zip(center,prev,following))
                        for balance in (.4,.95):
                            c=(1.-balance)*d+balance*f
                            c/=c[0,0]
                            for level in (.001,.09,1.2):
                                noise=c[:,:n]+level*err+np.eye(n)*1.e-6
                                l=np.linalg.cholesky(noise)
                                w=np.linalg.solve(l,np.eye(n))
                                p=w.T@w
                                ld=2.*np.log(l.diagonal()).sum()
                                yield (axis,wide,length,u,v,balance,level),p,ld,p@c[:,n:]


def build(mode,device,ratio=.53):
    return matrices(mode,device,families(mode,ratio))


def matrices(mode,device,items):
    s=physics.graph(mode)[1]
    rows=list(items)
    def make(t):return torch.as_tensor(np.ascontiguousarray(t),dtype=torch.double,device=device)
    def stack(i):
        vals=np.stack([r[i]for r in rows])
        if vals.ndim==3:vals=vals.transpose(1,0,2).reshape(len(s),-1)
        return make(vals)
    return make(s.T),stack(1),stack(2),stack(3),stack(0)


def estimate(x,bank,temp=.36):
    g,p,d,m,r=bank
    dx=x.double()@g
    n=dx.shape[-1]
    rate=dx.square().mean(1,keepdim=True).sqrt().clamp_min(1.e-20)
    a=dx/rate
    e=((a@p).reshape(len(x),-1,n)*a[:,None]).sum(2)
    l=-.5*(d+n*(e/n).clamp_min(1.e-12).log())
    w=torch.softmax(l*temp,1)
    u=(dx@m).reshape(len(x),-1,16)
    pred=(u*w[:,:,None]).sum(1)
    mean=w@r
    var=(w@r.square()-mean.square()).clamp_min(0.)
    power=(u.square().mean(2)*w).sum(1,keepdim=True)
    snr=pred.square().mean(1,keepdim=True)/(power+rate.square()*.006)
    stats=torch.cat((snr,l.amax(1,keepdim=True),mean,var),1)
    return A.bounded(pred,rate*1.25),stats
