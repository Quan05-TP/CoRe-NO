"""Continuous time, sparse-array acoustic kernel controls.

Implement the isotropic plane wave covariance with ordinary or spherical
Bessel functions. Infer bandwidth, clock and noise on the given history.
For the oriented alternative the wave gains a preferred horizontal or
vertical direction, without receiving the actual microphone spacing,
source, duration, room identifier or solver. See KERNEL.md.
"""
import time,math
import numpy as np
from scipy import special
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from transport28 import families as F
from escape30 import aperture
from .material import MODE


def offsets():
    a=F.geometry(MODE)
    return (a[:,None]-a[None]).transpose(2,0,1)


def diffuse(v,band,order=3,lag=None):
    x,y,t=offsets() if lag is None else lag
    r=np.hypot(x,y)/v
    # Integrate analytically over directions and by midpoint
    # quadrature over w in a smooth band. No DFT wraparound.
    w=(np.arange(48)+.5)*(np.pi/48.)
    p=(.07+w)**.5*np.exp(-.5*(w/band)**4)
    p/=p.sum()
    z=np.zeros_like(r)
    B=(lambda x:np.sinc(x/np.pi)) if order==3 else special.j0
    for f,g in zip(w,p):
        if g>1.e-12:z+=g*np.cos(f*t)*B(f*r)
    return z


def oriented(v,angle,band,opening=.5,lag=None):
    x,y,t=offsets()if lag is None else lag
    z=np.zeros_like(t)
    # Directional quadrature with a Gaussian envelope in frequency.
    # The Fourier transform of the Gaussian is evaluated in time.
    for u in (.82,1.12):
        for s in (-.8,-.15,.15,.8):
            a=angle+s*opening
            dt=t-u*(x*np.cos(a)+y*np.sin(a))/v
            z+=np.exp(-.5*(.55*band*dt)**2)*np.cos(band*dt)
    return z/8.


def compress(k):
    a=np.eye(107)[:91]
    a[75:,91:]=-np.eye(16)
    cov=a@k@a.T
    return .5*(cov+cov.T)


def kernels(name):
    lag=offsets()
    if name in ("Spherical","Circular"):
        for speed in (.36,.57,.75,1.,1.36,1.7,2.4):
            for band in (.27,.48,.87,1.55,2.7):
                yield compress(diffuse(speed,band,3 if name=="Spherical"else 2,lag))
    elif name=="Directed":
        for speed in (.45,.73,1.,1.36,1.8):
            for angle in np.arange(12)*(np.pi/6):
                for band in (.42,.93,1.87):
                    yield compress(oriented(speed,angle,band,lag=lag))
    elif name=="Periodic":
        yield aperture.periodic(MODE)
    elif name=="Drift":
        x,y,t=lag
        for speed in (.094,.35,.87,1.45):
            for angle in np.arange(8)*(np.pi/4):
                for width in (.8,2.,4.,8.):
                    dx=x-speed*np.cos(angle)*t
                    dy=y-speed*np.sin(angle)*t
                    yield compress(np.exp(-.5*((dx*dx+dy*dy)/width**2+(t*.15)**2)))
    else:raise ValueError(name)


def parts(cov,eps):
    p,ld,b,e=aperture.solver(cov,noise=eps**2)
    assert abs(p.sum(0)).max()<.00002
    assert np.min(np.linalg.eigvalsh(e))>-.00003
    return p,ld,b,e


def fit(name):
    noise=(.001,.018,.125)
    obs=[]
    for c in kernels(name):
        for eps in noise:
            obs.append(parts(c,eps))
    q,ld,b,e=map(np.stack,zip(*obs))
    i,j=np.triu_indices(75)
    metric=(q[:,i,j]*(1.+(i!=j))).T.copy()
    return dict(precision=metric,logdet=ld,cross=b,
                residue=e,idx=(i,j))


def evaluate(a,bank,temp=1.):
    # Integrate a flat location and log-uniform scale. This is a
    # likelihood comparison of contrasts across covariance templates.
    x=a.astype(float)
    x=x-x.mean(1,keepdims=True)
    scale=np.linalg.norm(x,axis=1,keepdims=True).clip(1.e-24)
    x=x/scale
    i,j=bank["idx"]
    cost=(x[:,i]*x[:,j])@bank["precision"]
    cost=(cost/74.).clip(min=1.e-22)
    evidence=-.5*(bank["logdet"]+74.*np.log(cost))
    logits=evidence/temp
    mass=logsumexp(logits,axis=1)
    post=np.exp(logits-mass[:,None])
    b=bank["cross"]
    m=x@b.transpose(1,0,2).reshape(75,-1)
    m=m.reshape(len(x),len(b),16)
    mean=(post[:,None]@m)[:,0]
    power=np.einsum("ij,ij->i",mean,mean)
    delta=m-mean[:,None]
    uncertain=np.einsum("ijk,ijk->ij",delta,delta)
    trace=np.trace(bank["residue"],axis1=1,axis2=2)
    risk=(post*(uncertain+cost*(74./72.)*trace)).sum(1)
    a=power/np.maximum(risk+power,1.e-22)
    return np.column_stack([mean*scale,mass-np.log(len(b)),(post**2).sum(1),
                          a,np.sqrt(np.maximum(risk,0.))*scale[:,0]])


def read(x,bank,temp=1.,batch=256):
    with threadpool_limits(1):
        out=np.concatenate([evaluate(x[j:j+batch],bank,temp)for j in range(0,len(x),batch)])
    assert np.isfinite(out).all()
    return out


def check():
    rng=np.random.default_rng(3437)
    x=rng.normal(size=(8,75))
    with threadpool_limits(1):
        for name in ("Spherical","Circular","Directed","Drift","Periodic"):
            t=time.perf_counter()
            a=fit(name)
            u=read(x,a)
            q=read(.25*x+7.,a,batch=3)
            np.testing.assert_allclose(q[:,:16],u[:,:16]*.25,atol=1.e-8)
            np.testing.assert_allclose(q[:,16:19],u[:,16:19],atol=1.e-8)
            np.testing.assert_allclose(read(np.ones_like(x),a)[:,:16],0.,atol=1.e-16)
            print(name,len(a["cross"]),round(time.perf_counter()-t,2),flush=True)
