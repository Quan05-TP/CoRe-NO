"""Robust multiplicative continuation for scalar channels of six public priors.

Fit pools all source objects. The response-disagreement profile of an object
and channel locates a small set of calibration templates. No system labels,
other test objects or target measurements enter the weights. An interior
strip of outer training sites on separate objects selects the prior and
tests whether a spatial gain improves on leaving it alone. The gain uses
square-symmetric features. This symmetry is a modeling assumption.
"""
import numpy as np


def _arrays(part,training):
    if not training and 'y' in part:
        raise ValueError('target labels forbidden')
    f,q,w = (np.asarray(part[k],dtype=float) for k in ('f','q','w'))
    if (f.ndim!=4 or f.shape[-1]!=6 or q.shape!=(*f.shape[:2],2)
            or w.shape!=f.shape[:2] or min(f.shape)<1 or np.any(w<0)
            or not all(np.isfinite(v).all() for v in (f,q,w)) or (w.sum(1)<=0).any()):
        raise ValueError('bad public prior arrays')
    return f,q,w/w.sum(1,keepdims=True)


def _profile(f,w):
    # Across-site pair distances and relative spatial variation. Avoid
    # pointwise division near zero crossings of signed velocity/pressure.
    w = w[:,:,None,None]
    rms = np.sqrt((w*f**2).sum(1))
    unit = np.sqrt((rms**2).mean(-1,keepdims=True)).clip(1.e-30)
    delta = np.sqrt((w*(f-f[...,:1])**2).sum(1))/unit
    mean = (w*f).sum(1,keepdims=True)
    std = np.sqrt((w*(f-mean)**2).sum(1))
    cv = std/np.maximum(rms,1.e-8*unit)
    relative = cv/np.maximum(cv.mean(-1,keepdims=True),1.e-6)
    # Separate the amount of disagreement from its distribution over
    # estimates, which often persists across changes in the query region.
    direction = delta/np.linalg.norm(delta,axis=-1,keepdims=True).clip(1.e-6)
    desc = np.concatenate((direction,relative.clip(0.,2.),
                           np.log1p(10*delta.mean(-1,keepdims=True))*.3),axis=-1)
    return desc,unit


def _dist(x,centers):
    return ((x[:,None]-centers[None])**2).sum(2)


def _centers(x):
    # Six deterministic farthest-first prototypes refined on the pooled set.
    centers = [x[np.argmin(_dist(x,x.mean(0,keepdims=True))[:,0])]]
    for _ in range(5):
        d = _dist(x,np.array(centers)).min(1)
        centers.append(x[d.argmax()])
    centers = np.array(centers)
    for _ in range(8):
        labels = _dist(x,centers).argmin(1)
        for j in range(len(centers)):
            if (labels==j).any():
                centers[j] = x[labels==j].mean(0)
    return centers


def _basis(q):
    a,b = np.sort(np.abs(q-.5),axis=-1).T
    return np.column_stack((np.ones(len(a)),a,b,a*a,b*b,np.hypot(.5-a,.5-b)))


def _gain(x,f,y,w):
    # Residuals of the log ratio have bounded influence, including at
    # incompatible signs. The candidate must still beat the identity.
    ratio = np.sign(f)*y/np.maximum(np.abs(f),1.e-9)
    log = np.log(ratio.clip(.001,1000.))
    weight = w/w.sum()
    robust = weight
    for _ in range(6):
        a = x.T*robust
        beta = np.linalg.solve(a@x+1.e-6*np.eye(x.shape[1]),a@log)
        robust = weight/np.hypot(1.,(x@beta-log)/.05)
    return beta


def _template(x,q,f,y,w,objects):
    zero = np.zeros(x.shape[1])
    if len(np.unique(objects))<8:
        return 0,zero
    distance = np.max(abs(q-.5),axis=1)
    outer = distance>=np.quantile(distance,.15)
    build = (objects%4!=0)&outer
    check = (objects%4==0)&~outer
    if min(build.sum(),check.sum())<8:
        return 0,zero
    identity = np.median(abs(f[check]-y[check,None]),axis=0)
    slot = int(np.argmin(identity))
    best,gain = .98*identity[slot],False
    for j in range(6):
        z = f[:,j]
        stable = np.mean((z[build]*y[build]>0)&(np.abs(z[build])>1.e-6))
        if stable<.95:
            continue
        b = _gain(x[build],z[build],y[build],w[build])
        pred = z[check]*np.exp((x[check]@b).clip(-5.,5.))
        score = np.median(abs(pred-y[check]))
        if score<best:
            best,slot,gain = score,j,True
    return slot,_gain(x,f[:,slot],y,w) if gain else zero


def fit(parts):
    """Fit from labeled numpy source dictionaries, with no per-part models."""
    descriptors,rows = [],[]
    offset = 0
    sample = 0
    for part in parts:
        f,q,w = _arrays(part,True)
        y = np.asarray(part['y'],float)
        if y.shape!=f.shape[:-1] or not np.isfinite(y).all():
            raise ValueError('bad source targets')
        n,_,c,_ = f.shape
        desc,unit = _profile(f,w)
        descriptors.append(desc.reshape(-1,desc.shape[-1]))
        i,j,k = np.nonzero(np.broadcast_to((w>0)[:,:,None],y.shape))
        scale = unit[i,k]
        rows.append((offset+i*c+k,sample+i,q[i,j],f[i,j,k]/scale,
                     y[i,j,k]/scale[:,0],w[i,j]/c))
        offset += n*c
        sample += n
    if not rows:
        raise ValueError('missing source objects')
    x = np.concatenate(descriptors)
    centers = _centers(x)
    d = _dist(x,centers)
    ids,objects,q,f,y,w = (np.concatenate(col) for col in zip(*rows))
    phi = _basis(q)
    slots,beta = [],[]
    known = {}
    for j in range(len(centers)):
        # Overlapping neighborhoods avoid fitting a high-leverage gain to an
        # isolated extreme profile. Identical neighborhoods share the fit.
        close = d[:,j] <= .45**2
        key = np.packbits(close).tobytes()
        if key not in known:
            mask = close[ids]
            known[key] = _template(phi[mask],q[mask],f[mask],y[mask],w[mask],objects[mask])
        anchor,gain = known[key]
        slots.append(anchor)
        beta.append(gain)
    return dict(centers=centers,slots=np.asarray(slots),beta=np.array(beta))


def predict(state,part):
    """Return [N,Q,C] with each mixture computed from one object's f only."""
    f,q,w = _arrays(part,False)
    n,m,c,_ = f.shape
    desc,_ = _profile(f,w)
    d = _dist(desc.reshape(n*c,-1),state['centers'])
    radius = np.sqrt(d.min(1))
    mix = np.exp(-(d-d.min(1,keepdims=True))/.04)
    mix /= mix.sum(1,keepdims=True)
    # Shrink to the first public prior for profiles beyond local support.
    trust = np.exp(-np.maximum(0.,radius-.8)**2/.16)
    mix = (mix*trust[:,None]).reshape(n,c,-1)
    log = _basis(q.reshape(-1,2))@state['beta'].T
    gain = np.exp(log.clip(-5.,5.)).reshape(n,m,-1)
    y = f[...,0]*(1.-trust.reshape(n,1,c))
    for j,slot in enumerate(state['slots']):
        y += f[...,slot]*gain[:,:,None,j]*mix[:,None,:,j]
    if not np.isfinite(y).all():
        raise ValueError('nonfinite log-gain prediction')
    return y.astype('f4')
