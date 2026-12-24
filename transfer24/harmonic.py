"""Conditional decision on a family of hidden responses.

Use the carrier of an observed trace, its fitted residual, and competing
propagation paths as inputs. The main feature is complex agreement
between paths at *different* depths. Heat and wave candidates use the
same transform. Point estimates of a medium or velocity need not exist.
"""
import numpy as np
from functools import lru_cache
from . import advection as A
B = A.B


def basis(n=4):
    i = np.arange(n)
    v = np.cos(np.pi*i[None,:]*(i[:,None]+.5)/n)*np.sqrt(2./n)
    v[:,0] /= np.sqrt(2.)
    return v


@lru_cache(None)
def subspaces():
    # Four orthogonal groups: mean, variation across the rays, along
    # the rays, and oblique texture. A second scale split distinguishes
    # the first harmonic from unresolved high modes in each direction.
    a,b = np.indices((4,4)).reshape(2,16)
    p = np.kron(basis(),basis())
    g = np.zeros(len(a),int)
    g[(a>0)&(b==0)] = 1 + (a[(a>0)&(b==0)]>1).astype(int)
    g[(a==0)&(b>0)] = 3 + (b[(a==0)&(b>0)]>1).astype(int)
    g[(a>0)&(b>0)] = 5 + ((a+b)[(a>0)&(b>0)]>3).astype(int)
    # Each matrix is a projection. Return spatial coordinates for
    # direct comparison with the instantaneous loss on the interior.
    return np.stack([p[:,g==j]@p[:,g==j].T for j in range(7)])


def divide(y):
    return np.einsum("...i,gij->...gj",y,subspaces())


def magnitude(x):
    return np.sqrt(np.mean(np.abs(x)**2,axis=-1))


def direction(a,b):
    return np.mean(a*b.conj(),axis=-1)/(magnitude(a)*magnitude(b)).clip(1.e-14)


def harmonic(v):
    """Split each line into two inward-facing rays. Do not double count."""
    y = v.reshape(*v.shape[:-1],4,4,10)
    h = np.concatenate([y[...,:5],y[...,::-1][...,:5]],axis=-2)
    q = h[...,0,:,:]-h[...,2,:,:]+1j*(h[...,3,:,:]-h[...,1,:,:])
    return q.swapaxes(-1,-2)


def phase(y,r):
    # Reference: complex mean of competing hidden fields. The ratio at
    # one location conflates a wrong anchor with a wrong travel time.
    a,b = harmonic(y),harmonic(r)
    cos = direction(a,b)
    power = magnitude(a)
    c = power/magnitude(b).clip(1.e-12)
    u = a[...,1:,:]*a[...,:-1,:].conj()
    v = b[...,1:,:]*b[...,:-1,:].conj()
    e = direction(u,v)
    f = direction(a[...,1:,:]*a[...,:1,:].conj(),b[...,1:,:]*b[...,:1,:].conj())
    return np.concatenate([cos.real,abs(cos.imag),np.log(c+.02).clip(-4.,4.),
                           e.real,abs(e.imag),f.real,abs(f.imag)],-1)


@lru_cache(None)
def displacements(mode):
    i,j,t = B.geometry(mode)[0].T
    x,y = np.triu_indices(75,1)
    a,b,c = abs(i[x]-i[y]),abs(j[x]-j[y]),abs(t[x]-t[y])
    masks = [(a+b==0)&(c==1),(a+b==0)&(c>=2),
             (b+c==0)&(a<=2),(a+c==0)&(b<=2)]
    return [(x[m],y[m]) for m in masks if np.any(m)]


def pressure(x,traces,mode):
    # Contrast between observed exterior gradients and fitted gradients.
    # Always compute the relative RMS and alignment without future labels.
    z = x[:,None,:].astype("f8")
    out = []
    def compare(a,b):
        s = magnitude(a).clip(1.e-9)
        out.extend([np.log(magnitude(b-a)/s+.003),direction(a,b),
                    np.log(.01+magnitude(b)/s)])
    compare(z,traces)
    for i,j in displacements(mode):
        compare(z[...,i]-z[...,j],traces[...,i]-traces[...,j])
    for t in np.unique(B.geometry(mode)[0][:,2]):
        w = B.geometry(mode)[0][:,2]==t
        compare(z[...,w],traces[...,w])
    return np.stack(out,-1)


def geometry(y,w,base):
    # y [n,k,160]. Compare a candidate with a leave-one-out pool as
    # well as the original anchor, to expose shared or conflicting modes.
    f = (y*w[...,None]).sum(1,keepdims=True)
    h = (y.sum(1,keepdims=True)-y)/(y.shape[1]-1)
    front = phase(y,f)
    outside = phase(y,h)
    q = divide(y[...,A.CORE])
    anchors = [divide(v[...,A.CORE]) for v in (f,h)]+[divide(base[:,None])]
    z = magnitude(q)
    signal = magnitude(f).clip(1.e-10)
    local = [np.log(.002+z/signal[...,None])]
    for g in anchors:
        energy = magnitude(g)
        local.extend([direction(q,g),np.log(.01+z/energy.clip(1.e-10)),
                      np.log(.002+magnitude(q-g)/signal[...,None])])
    return np.concatenate([front,outside],-1),np.stack(local,-1),q


def describe(x,record,mode):
    from . import mixture as M
    o = record
    f = o["fit"]
    u = f[:,:,3]+.0015*f[:,:,4]
    logw = -u/.04+.15*f[:,:,7]
    w = M.responsibility(logw)
    v = o["rays"].astype("f8")
    exposure = M.responsibility(o["prior"]/2.5)
    b = (exposure[:,:,None]*o["linear"]).sum(1)
    own = f[:,:,0].astype(int)
    s = np.arange(len(own))[:,None],own
    lev = np.stack([own,f[:,:,1]/10.,f[:,:,2],np.log(u+.0001),
                    f[:,:,3],f[:,:,4]/20.,f[:,:,5]/50.,f[:,:,6]/5.,
                    f[:,:,7].clip(-8.,0.),exposure[s],o["trust"][s],w,
                    np.sqrt(u)-np.sqrt(u.min(1,keepdims=True))],-1)
    raw = pressure(x,o["traces"].astype(float),mode)
    cross,groups,q = geometry(v,w,b)
    return dict(evidence=lev,alignment=raw,transport=cross,
                modal=groups,field=q,anchor=divide(b),weight=w,full=v)
