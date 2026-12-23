"""Unsplit first-order acoustic system with normal MC corrections.

Two tests, using a square grid with K=4 and relative step dt=Delta t/h.
1. Compare to alternating directional propagation at the same dt.
2. Vary the projection used by the MC limiter across interfaces.
Independent, vectorized implementation. No public trajectories.
"""
import torch
import numpy as np
from ..h15 import riemann

def adjacent(a,direction,k):
    ix=torch.arange(a.size(direction),device=a.device)+k
    return torch.index_select(a,direction,ix.clamp(0,a.size(direction)-1))


def ghosts(a,axis,k,kind,velocity):
    # In the acoustic test both walls normal to x reflect. In the duct
    # test only the lower boundary in each direction reflects.
    lower,upper=((axis==1,axis==1) if kind=="sides" else (True,False))
    n=a.size(axis)
    m=torch.arange(n,device=a.device)+k
    left=(m<0)&lower
    right=(m>=n)&upper
    ids=torch.where(left,-1-m,torch.where(right,2*n-1-m,m)).clamp(0,n-1)
    x=a.index_select(axis,ids)
    if not velocity:return x
    shape=[1,1,1]
    shape[axis]=n
    return torch.where((left|right).reshape(shape),-x,x)


def flux(p,v,z,axis,dt,kind="duct",project=True):
    def ghost(a,k):return ghosts(a,axis,k,kind,a is v)
    P,V,Z=[[ghost(a,k)for k in range(-2,3)]for a in (p,v,z)]
    left=[]
    right=[]
    for i in range(4):
        a,b=Z[i],Z[i+1]
        dv=V[i+1]-V[i]
        dp=P[i+1]-P[i]
        left.append((b*dv-dp)/(a+b))
        right.append((a*dv+dp)/(a+b))

    def limited(k,sign):
        # q_k = amplitude * (sign * impedance, 1) for the two
        # components p,v. Project the upwind wave onto q_k.
        f=right if sign==1 else left
        j=k-sign
        zidx=k+(sign==1)
        zd=Z[zidx]
        up=Z[zidx-sign]
        scalar=(1.+zd*up)/(1.+zd.square()) if project else 1.
        return .5*(1.-dt*4./zd)*riemann.mc(f[k],scalar*f[j])

    a,b=limited(1,-1),limited(1,1)
    c,d=limited(2,-1),limited(2,1)
    q=4.*dt
    fluct=q*(right[1]+left[2])
    corr=q*(b-a-d+c)
    change=q*((left[2]-right[1]+b-c)/z+a/Z[1]-d/Z[3])
    return fluct,corr,change

def corner(a,z,axis,dt):
    """Apply transverse fluctuations to signed pressure jumps only.

    The second component of the *normal* fluctuation is tangential to
    the cross solve. The cross Riemann problem has zero input velocity.
    """
    l=adjacent(z,axis,-1)
    r=adjacent(z,axis,1)
    m=adjacent(a,axis,-1)
    p=adjacent(a,axis,1)
    h=dt*2.
    dp=h*((a-m)/(z+l)+(a-p)/(z+r))
    dv=h*((a/r+p/z)/(z+r)-(a/l+m/z)/(z+l))
    return dp,dv

def joint(p,u,v,z,dt,kind="duct",project=True):
    x,c,du=flux(p,u,z,1,dt,kind,project)
    y,d,dv=flux(p,v,z,2,dt,kind,project)
    a,r=corner(x,z,2,dt)
    b,s=corner(y,z,1,dt)
    return p-x-y+c+d+a+b,u+du+s,v+dv+r

def split(p,u,v,z,dt,kind="duct",project=True,flip=False):
    axes=(2,1)if flip else (1,2)
    q=[p,u,v]
    for dim in axes:
        x,c,a=flux(q[0],q[dim],z,dim,dt,kind,project)
        q[0]=q[0]-x+c
        q[dim]=q[dim]+a
    return tuple(q)
