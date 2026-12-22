"""Mode-wise recovery and scalar shrinkage using independent source trajectories."""
import numpy as np
from .laws import ROT


def descriptors(modes,features):
    # Tests condition on the same normalized observations as the direct reader.
    common=features[...,:7]
    energy=np.mean(common**2,axis=2)
    agree=abs(np.sign(common).mean(2))
    ratio=modes**2/(.0001+energy)
    return np.stack([features[:,:,7],agree,features[:,:,11],
                     np.log1p(ratio),np.arcsinh(8*abs(modes))],axis=2)


def calibrate(p,feat,sd,y):
    """Fit a conditional projection and a separate helpfulness probability.

    Only the first len(y) rows are labeled. No normalization uses other
    queries. Shrinkage estimates E[target*p]/E[p*p] for each query mode
    from source neighbors. A zero prediction incurs zero change, and is a
    valid decision. Empirical probabilities here have no coverage guarantee.
    """
    n=len(y)
    if p.shape!=(len(sd),16) or n<4 or n>=len(p):
        raise ValueError("calibration split")
    a=p@ROT/sd
    truth=y@ROT/sd[:n]
    f=descriptors(a,feat)
    # Same frequency across histories. All distances use fixed scales.
    dist=(((f[n:,None]-f[None,:n])/[.35,.4,.25,1.,.8])**2).sum(-1)
    kernel=np.exp(-.5*dist)
    # Include every calibration row at small weight to stabilize near-empty neighborhoods.
    w=kernel+.06
    w/=w.sum(1,keepdims=True)
    yp=a[:n]*truth
    pp=a[:n]**2
    yy=truth**2
    normalize=1./(yy.mean(1,keepdims=True)+.03**2)
    E=lambda values:(w*values[None]).sum(1)
    cross=E(yp*normalize)
    square=E(pp*normalize)
    # Exact unconstrained optimum for a weighted quadratic loss, clipped to
    # [0,1]. A weak identity prior prevents shrinkage on tiny estimates.
    alpha=np.clip((cross+.002)/(square+.002),0,1)
    strength=E((2*yp>pp).astype(float))
    # An empirical estimate of expected fractional error reduction.
    gain=(2*alpha*cross-alpha**2*square)/(E(yy*normalize)+.002)
    score=gain*np.sqrt(E(np.ones_like(yp))*strength)
    projected=(alpha*a[n:])@ROT.T*sd[n:]
    return projected,dict(alpha=alpha,prob=strength,score=score,
                          support=kernel.mean(1),analytic=feat[n:,:,7])
