"""Covariances across an exterior array and future interior increments.

The carrier lives on a travel-time coordinate. The same observation
operator is used in both families. A directed pulse moves with signed
time of flight. A transported pattern also has a transverse roll which
can persist when its short coherent component has decayed.
"""
import numpy as np
from transport28.families import geometry, contrast, dispersion
from transport28.increments import graph


def radial(grid, planar=False):
    x,y,t=grid.T
    x,y=x-9.5,y-9.5
    # No file's event time, sensor origin, crop, band or direction is
    # given here. A source on either side can launch in either axis.
    for turn in range(4):
        a,b=((x,y),(-x,-y),(-y,x),(y,-x))[turn]
        for depth in (14.,23.):
            for shift in (-8.,-3.,0.,3.,8.):
                if planar:
                    d=b-shift*a/depth
                else:
                    d=np.hypot(a-shift,b+depth)-np.hypot(shift,depth)
                for speed in (.62,.85,1.07,1.32,1.67,2.05,2.66):
                    phase=d/speed-t
                    lag=phase[:75,None]-phase
                    lateral=(a[:75,None]-a)/12.
                    for omega in (1.15,1.98):
                        w=.44*omega
                        c=np.cos(omega*lag)*np.exp(-.5*((w*lag)**2+lateral**2))
                        yield ("pulse",turn,depth,shift,speed,omega),c


def moving(grid,short=False):
    dx,dy,dt=(grid[:75,None]-grid[None]).transpose(2,0,1)
    # Streamwise transport and a standing transverse cell. A small
    # plume can move more rapidly than the surrounding coherent roll.
    for j,(x,y)in enumerate(((dx,dy),(dy,dx))):
        for u in (-1.,-.5,0.,.5,1.):
            for v in (-.58,0.,.58):
                for length,tau in ((.85,.6),(1.8,.31),(3.4,.19),(5.,.068)):
                    a=x-u*dt
                    b=y-v*dt
                    blob=np.exp(-.5*((a/length)**2+(b/(1.6*length))**2+(tau*dt)**2))
                    for mode in (0.,1.,2.25,4.25):
                        broad=np.exp(-.5*((x/10.)**2+((y-.4*v*dt)/9.)**2+(.68*tau*dt)**2))
                        roll=broad*np.cos(np.pi*.1*mode*(x-.18*u*dt))
                        c=blob if short else (.54*blob+.46*roll)
                        yield ("roll",j,u,v,length,tau,mode),c


def nuisance(grid):
    dx,dy,dt=(grid[:75,None]-grid[None]).transpose(2,0,1)
    for a in (.42,1.2,2.8,5.):
        r=np.hypot(dx,dy)/a
        for b in (.002,.014,.12,.5,2.):
            c=(1.+r)*np.exp(-r-b*np.abs(dt))
            yield ("random",a,b),c
    yield ("random",0.,0.),np.eye(75,len(grid))


def law(mode,option="full"):
    grid=geometry(mode)
    for label,c in radial(grid,option=="flat"):
        for eta in (.012,.32):
            yield (*label,eta),c,eta
    for label,c in moving(grid,option=="short"):
        for eta in (.0002,.035,.55):
            yield (*label,eta),c,eta
    for label,c in dispersion(grid):
        for eta in (.0000002,.0001,.01):
            yield (*label,eta),c,eta
    for label,c in nuisance(grid):
        yield (*label,.001),c,.001


def study(groups,core):
    # The complete second moments are only fit on permitted simulation
    # training samples. One increment map per family, including scale.
    import torch
    if groups is None:
        return [np.eye(91)]*3
    sums=[]
    for group in groups:
        n=0
        mat=torch.zeros(91,91,device=group.device,dtype=torch.double)
        for rows in group[:98304].split(8192):
            v=rows.flatten(0,1).double()
            x=v[:,:75]-v[:,:75].mean(1,keepdim=True)
            s=x.square().mean(1,keepdim=True).sqrt().clamp_min(1.e-15)
            q=torch.cat([x,v[:,75+core]],1)/s
            mat+=q.T@q
            n+=len(q)
        sums.append((mat/n).cpu().numpy())
    return sums


def path(label,c,eta):
    # Restricted likelihood removes the constant level direction.
    # Contrasts at an earlier cutoff give predictive evidence on the
    # last complete frame, without observing a single internal label.
    xx=c[:,:75]+np.eye(75)*eta
    xy=c[:,75:91]-c[:,91:] if c.shape[1]==107 else c[:,75:]
    return label,xx,xy


def components(mode,sums,option="full"):
    for i,s in enumerate(sums):
        for eta in (.00003,.001,.015,.12):
            yield path(("study",i,eta),s[:75],eta)
    for label,c,eta in law(mode,option):
        yield path(label,c,eta)


def decompose(mode,sums,option="full"):
    train=np.flatnonzero(geometry(mode)[:75,2]<0)
    for label,xx,xy in components(mode,sums,option):
        p,l=contrast(xx,0.)
        v,h=contrast(xx[train[:,None],train],0.)
        yield label,p,l,v,h,p@xy
