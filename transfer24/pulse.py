"""A variable-speed experiment with a matched adjoint for unmeasured media.

Cell units always refer to a 20 by 20 grid. All values of the predicted
speed and initial excitation are fitted to selected outer readings or
drawn from the training ensemble. No public velocity field is consumed.
"""
from functools import lru_cache
import numpy as np
from numba import njit
from . import groups as G
from .resonance import plan


@njit(nogil=True)
def march(u,c,m,cut,grid,keep):
    # Non-divergence wave update. First order outgoing condition on
    # the last node in the propagation direction. The first step
    # represents zero velocity at the initial displacement.
    n = len(u)
    a = np.zeros((2+(cut+2)*m if keep else 3,n,n),u.dtype)
    a[1] = u
    n0 = len(a)
    val = np.zeros(len(grid),u.dtype)
    block = n//20
    r = c*(n/(20.*m))
    b = (r-1.)/(r+1.)
    f = r*r/12.
    for t in range((cut+2)*m):
        prev,v,w = a[t%n0],a[(t+1)%n0],a[(t+2)%n0]
        scale = .5 if not t else 1.
        for i in range(1,n-1):
            for j in range(1,n-1):
                s = v[i,j]
                p = v[i-1,j]+v[i+1,j]-2*s
                q = v[i,j-1]+v[i,j+1]-2*s
                if i>1 and i<n-2:
                    p = 16.*p - (v[i-2,j]+v[i+2,j]-2*s)
                else:
                    p *= 12.
                if j>1 and j<n-2:
                    q = 16.*q - (v[i,j-2]+v[i,j+2]-2*s)
                else:
                    q *= 12.
                w[i,j] = scale*(2*s-prev[i,j]+f[i,j]*(p+q))
        for j in range(1,n-1):
            w[0,j] = v[1,j]+b[0,j]*(w[1,j]-v[0,j])
            w[n-1,j] = v[n-2,j]+b[n-1,j]*(w[n-2,j]-v[n-1,j])
            w[j,0] = v[j,1]+b[j,0]*(w[j,1]-v[j,0])
            w[j,n-1] = v[j,n-2]+b[j,n-1]*(w[j,n-2]-v[j,n-1])
        for i,j in ((0,1),(n-1,n-2)):
            for k,l in ((0,1),(n-1,n-2)):
                w[i,k] = .5*(w[j,k]+w[i,l])
        if not (t+1)%m:
            current = (t+1)//m - cut
            for h in range(len(grid)):
                dt = grid[h,2]
                if dt==current or (current==1 and dt==2):
                    p1,p2 = grid[h,0]*block,grid[h,1]*block
                    z = 0.
                    for i in range(p1,p1+block):
                        for j in range(p2,p2+block):
                            z += w[i,j]
                    val[h] += (1 if current!=1 or dt==1 else -1)*z/(block*block)
    return val,a


@njit(nogil=True)
def adjoint(c,m,cut,grid,a,residual):
    n = len(c)
    block = n//20
    r = c*(n/(20.*m))
    b = (r-1.)/(r+1.)
    db = 2./((r+1.)**2)
    f = r*r/12.
    d = np.zeros((3,n,n),c.dtype)
    grad = np.zeros_like(c)
    for t in range((cut+2)*m-1,-1,-1):
        p,v,w = a[t],a[t+1],a[t+2]
        dp,dv,dw = d[t%3],d[(t+1)%3],d[(t+2)%3]
        dp[:,:] = 0.
        if not (t+1)%m:
            current = (t+1)//m-cut
            for h in range(len(grid)):
                dt = grid[h,2]
                if dt==current or (current==1 and dt==2):
                    p1,p2 = grid[h,0]*block,grid[h,1]*block
                    z = (1 if current!=1 or dt==1 else -1)*residual[h]/(block*block)
                    for i in range(p1,p1+block):
                        for j in range(p2,p2+block):
                            dw[i,j] += z
        for i,j in ((0,1),(n-1,n-2)):
            for k,l in ((0,1),(n-1,n-2)):
                dw[j,k] += .5*dw[i,k]
                dw[i,l] += .5*dw[i,k]
        for i,l in ((0,1),(n-1,n-2)):
            for j in range(1,n-1):
                s = dw[i,j]
                dv[l,j] += s
                dw[l,j] += b[i,j]*s
                dv[i,j] -= b[i,j]*s
                grad[i,j] += s*db[i,j]*(w[l,j]-v[i,j])
                s = dw[j,i]
                dv[j,l] += s
                dw[j,l] += b[j,i]*s
                dv[j,i] -= b[j,i]*s
                grad[j,i] += s*db[j,i]*(w[j,l]-v[j,i])
        scale = .5 if not t else 1.
        for i in range(1,n-1):
            for j in range(1,n-1):
                z = dw[i,j]*scale
                dp[i,j] -= z
                # Recover the finite-difference Laplacian by the
                # forward recurrence, then apply the transposed stencil.
                grad[i,j] += z*(w[i,j]/scale-2*v[i,j]+p[i,j])*(2./r[i,j])
                a0 = z*f[i,j]
                center = 2.*z
                if i>1 and i<n-2:
                    p0 = 16.*a0
                    dv[i-2,j] -= a0
                    dv[i+2,j] -= a0
                    center -= 30.*a0
                else:
                    p0 = 12.*a0
                    center -= 24.*a0
                dv[i-1,j] += p0
                dv[i+1,j] += p0
                if j>1 and j<n-2:
                    p0 = 16.*a0
                    dv[i,j-2] -= a0
                    dv[i,j+2] -= a0
                    center -= 30.*a0
                else:
                    p0 = 12.*a0
                    center -= 24.*a0
                dv[i,j-1] += p0
                dv[i,j+1] += p0
                dv[i,j] += center
    return d[1],grad*(n/(20.*m))


def check(mode,n,m,cut):
    rng = np.random.default_rng(1747324)
    grid = plan(mode).astype(np.int64)
    c = rng.uniform(.5,1.25,(n,n))
    p = rng.normal(size=c.shape)
    q = rng.normal(size=c.shape)
    u = rng.uniform(0.,1.,(n,n))
    h = rng.normal(size=len(grid))
    y,a = march(u,c,m,cut,grid,True)
    w = march(u,c,m,cut,grid,False)[0]
    np.testing.assert_array_equal(y,w)
    du,dc = adjoint(c,m,cut,grid,a,h)
    vals = []
    for alpha,beta in ((1,0),(0,1),(1,1)):
        def f(s):
            return march(u+s*alpha*p,c+s*beta*q,m,cut,grid,False)[0]@h
        step = 2.e-7
        exact = np.sum(du*(alpha*p))+np.sum(dc*(beta*q))
        num = (f(step)-f(-step))/(2*step)
        vals.append([exact,num,abs(num-exact)/(1+abs(exact))])
    return np.array(vals)
