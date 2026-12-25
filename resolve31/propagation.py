"""Frequency-resolved transmission through the blind strip.

The four increments have only one complex Fourier mode. Its phase
is meaningful for this short aperture, not an estimate of a physical
delay in seconds. Keep the mean and Nyquist terms in the full error.
"""
import numpy as np


def unpack(x):
    assert x.ndim==2 and x.shape[1]==160
    # Orientation is inward from either face. Four along-face cells.
    v=x.astype(float,copy=False).reshape(-1,4,4,10)
    return np.stack((v[:,:,:,:5],v[:,:,:,:4:-1]),axis=2)


def feature(v):
    # Raw increment fields and a unitary 4-point DFT at index 1.
    u=unpack(v)
    z=(u[:,0]-u[:,2]+1j*(u[:,3]-u[:,1]))*.5
    return u,z


def measured(y,p):
    """Additive statistics by increasing depth from the closer face.

    Spatial products use the first blind cell on the same path as
    the phase origin, never a separate unobserved reference for prediction.
    Relative phase agreement plus an explicit magnitude-sensitive score.
    """
    t,a=y
    q,b=feature(p)
    def energy(v):
        return np.square(np.abs(v)).sum((1,2))
    def cross(u,v):
        return (u.conj()*v).real.sum((1,2))
    # A window's error still includes the unresolvable Fourier terms.
    total=np.sqrt(np.square(t).mean((1,2,3)))
    error=np.sqrt(np.square(q-t).mean((1,2,3)))
    def relative(z):
        root=z[...,:1]
        # Separate real products so identical phases cancel exactly.
        return ((root.real*z.real+root.imag*z.imag)
                 +1j*(root.real*z.imag-root.imag*z.real))
    rz=relative(a)
    sz=relative(b)
    # Absolute and relative cosines weighted only by target support.
    def weighted(r,s):
        n=np.abs(s)
        u=np.divide(s,n,out=np.zeros_like(s),where=n>0.)
        weight=np.abs(r).sum((1,2))
        return cross(r,u),weight
    absval,abswt=weighted(a,b)
    val,wt=weighted(rz,sz)
    # Signed lag quadrature is more informative when the continuation
    # changes phase across the strip. A constant-in-space forecast earns
    # no credit on this signal, even for a perfectly tilted source.
    return np.stack([total,error,energy(a),energy(b),cross(a,b),
                     absval,abswt,val,wt,energy(rz.imag),energy(sz.imag),
                     cross(rz.imag,sz.imag)],-1)


def report(x):
    def div(a,b):
        return a/b if b>0 else 0.
    (hold,risk,y,p,real,absval,abswt,val,wt,t,q,c)=x
    return dict(hold=hold,rmse=risk,skill=100.*(1.-div(risk,hold)),
                truePower=y,predictedPower=p,cross=real,
                amplitude=np.sqrt(div(p,y)),coherence=div(real,np.sqrt(y*p)),
                absolute=div(absval,abswt),absoluteWeight=abswt,
                relative=div(val,wt),relativeWeight=wt,
                quadrature=div(c,np.sqrt(t*q)),trueTurning=t,predTurning=q,
                crossTurning=c,complexError=max(0.,p+y-2.*real))


def check():
    rng=np.random.default_rng(191036)
    a=rng.normal(size=(13,160))
    x=feature(a)
    np.testing.assert_allclose(np.fft.fft(x[0],axis=1,norm="ortho")[:,1],x[1])
    for s in (1.,.15,-1.,0.):
        r=measured(x,a*s).mean(0)
        for i,d in enumerate(r):
            q=report(d)
            np.testing.assert_allclose([q["skill"],q["absolute"],q["relative"],
                 q["amplitude"],q["quadrature"],q["coherence"]],
                 [100.*(1.-abs(1.-s)),np.sign(s),float(s!=0),abs(s),
                  float(i!=0 and s!=0),np.sign(s)],atol=2.e-10)
    b=np.broadcast_to(a.reshape(-1,4,4,10)[:,:,:,:1],(len(a),4,4,10))
    assert np.max(measured(x,b.reshape(-1,160))[:,:,10])==0.
    return True
