"""Kinematics on the measured graph. No hidden-state or sensor imputation.

Each vertex is an exterior measurement. A directed edge joins samples
one frame apart on a station. Model the increments as horizontal or
vertical waves, rolls, and short-lived local disturbances. A separate
observation-noise model on vertices induces negative correlations
between successive measurement errors on edges.
"""
import numpy as np
from . import families as K


def graph(mode):
    grid=K.geometry(mode)
    loc={tuple(r):j for j,r in enumerate(grid[:75])}
    ends=[(i,loc[tuple(r-(0,0,1))])for i,r in enumerate(grid[:75])
          if tuple(r-(0,0,1))in loc]
    a,b=np.asarray(ends).T
    change=np.eye(75)[a]-np.eye(75)[b]
    assert np.linalg.matrix_rank(change)==len(a)
    site=np.vstack((grid[a],grid[75:91]))
    return site,change


def modes(site,n):
    # The intervals share their sampling frequency. The common half-step
    # shift vanishes in all displacements. No target observations used.
    dx,dy,dt=(site[:n,None]-site[None]).transpose(2,0,1)
    for axis,(x,y)in enumerate(((dx,dy),(dy,dx))):
        for tau in (.025,.17,.48,1.3):
            for drift in (0.,.62,-.62):
                v=y-drift*dt
                for ell,long in ((.6,1.2),(1.3,2.4),(2.,4.),(3.,6.),(5.,8.)):
                    small=np.exp(-.5*((x/ell)**2+(v/long)**2))
                    for freq in (0.,.12,.23,.42):
                        plane=np.cos(np.pi*freq*x)*np.exp(-.5*((x/6.)**2+(v/7.)**2))
                        field=(.47*small+.53*plane)*np.exp(-.5*(tau*dt)**2)
                        yield (axis,tau,drift,ell,freq),field


def bank(mode):
    site,change=graph(mode)
    n=len(change)
    noise=(change@change.T)*.5
    for label,c in modes(site,n):
        for eta in (.004,.22,2.):
            m=c[:,:n]+eta*noise
            l=np.linalg.cholesky(m)
            w=np.linalg.solve(l,np.eye(n))
            p=w.T@w
            yield (*label,eta),p,2.*np.log(l.diagonal()).sum(),p@c[:,n:]


def features(mode,x,B):
    _,change=graph(mode)
    v=x.astype(float)@change.T
    n=len(change)
    norm=np.maximum(np.mean(v*v,1,keepdims=True),1.e-32)**.5
    z=v/norm
    a=np.asarray([k[1] for k in B])
    b=np.asarray([k[2] for k in B])
    c=np.asarray([k[3] for k in B])
    e=np.sum((z@a)*z[None],2).T
    return -.5*(n*np.log(np.maximum(1.e-8,e)/n)+b),(v@c).transpose(1,0,2)
