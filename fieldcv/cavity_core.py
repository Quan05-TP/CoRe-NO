"""Local quadratic continuation and short-memory forcing on the LDC grid.

An exploratory square-cavity prior. The quadratic core is regular at its
center. A first-order amplitude is fitted after squaring and translated by
the inferred displacement of its minimum. All coefficients use references.
"""
import numpy as np
from .ldc_profile import orders


def driver(x, style='memory'):
    """End value and short, trapezoidal averages of the forcing history."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] < 24 or not np.isfinite(x).all():
        raise ValueError("expected complete forcing histories")
    d = max(2, round(x.shape[1]/6))
    end = x[:, -1]
    lag = x[:, -1-d]
    if style == 'end':
        f = end[:, None]
    elif style == 'lag':
        f = np.column_stack((end, end-lag))
    elif style in ('memory', 'two'):
        means = []
        for i in range(2):
            j = x.shape[1]-1-i*d
            v = x[:, j-d:j+1]
            means.append((v[:, 1:]+v[:, :-1]).mean(1)*.5)
        f = np.column_stack((end, means[0], means[1]))
        if style == 'two':
            f = f[:, :2]
    else:
        raise ValueError('unknown driver')
    return f


def response(s, z, style, penalty=.01):
    n = len(s['x'])
    x = np.vstack((s['x'][..., 2], z['x'][..., 2]))
    u = driver(x, style)
    if style in ('end','lag'):
        a = (u-u[:n].mean(0))/u[:n].std(0).clip(1.e-6)
        X = np.column_stack((np.ones(len(u)), a/np.sqrt(u.shape[1])))
        G = (X @ X[:n].T)**2
        w = np.linalg.solve(G[:n]+penalty*np.eye(n), G[n:].T).T
    else:
        # Penalize remote history and nonlinear interactions more heavily.
        a = (u-u[:n].mean(0))/u[:n,0].std().clip(1.e-6)
        a = a*np.array([1.,1.,.32])[:u.shape[1]]
        G = (1. + a@a[:n].T)**2
        w = np.linalg.solve(G[:n]+penalty*np.eye(n), G[n:].T).T
    y = s['y'].astype(float)
    return np.einsum('ns,sqc->nqc', w, y)


def kernel(q, width):
    r = np.linalg.norm(q, axis=1)
    return np.exp(-np.minimum((r/width)**6, 30.))


def angular(u, harmonics):
    norm = np.linalg.norm(u, axis=-1)
    phi = np.arctan2(u[...,1],u[...,0])
    stack = [norm]
    if harmonics:
        stack += [norm**3, norm**3*np.cos(4*phi), norm**3*np.sin(4*phi)]
    return np.stack(stack,axis=-1)


def evaluate_amplitude(b, loc, weights):
    """Evaluate order-four harmonics by expanding (x + i*y)**4."""
    u = b[None,:,0]-loc[:,0:1]
    v = b[None,:,1]-loc[:,1:2]
    x, y = u*u, v*v
    t = x+y
    radius = np.sqrt(t)
    out = weights[:,0]*radius
    if weights.shape[1] == 4:
        out += weights[:,1]*t*radius
        out += (weights[:,2]*(t*t-8*x*y)+weights[:,3]*4*u*v*(x-y))/radius.clip(1.e-15)
    return out.clip(0)


def core(q, r, field, is_linear, *, offset=True, width=1.28, harmonics=True):
    """Extend inner-site fields by a local isotropic second-order Taylor model."""
    a = 4.*(np.asarray(q,float)-.5)
    b = 4.*(np.asarray(r,float)-.5)
    if field.ndim!=3 or field.shape[1]!=len(a) or field.shape[2]!=len(is_linear):
        raise ValueError('invalid site field')
    def features(t):
        f = np.column_stack((np.ones(len(t)), np.sum(t*t, axis=1), t))
        return f if offset else f[:, :2]
    X = features(a)
    W = X.T*kernel(a, width)
    reg = np.diag([0.,.005,.1,.1])[:len(W),:len(W)]
    proj = np.linalg.solve(W@X+reg, W)
    result = features(b)@(proj@field)
    for c in np.flatnonzero(is_linear):
        # A driver regression can extrapolate below zero. Project only
        # channels established as nonnegative on the reference panel.
        speed = field[:,:,c].clip(0.)
        y = speed**2
        gamma = y @ proj.T
        curv = gamma[:, 1].clip(1.e-8)
        loc = -.5*gamma[:, 2:4]/curv[:, None] if offset else np.zeros((len(y),2))
        norm = np.linalg.norm(loc,axis=1)
        loc *= (np.minimum(1., .25/norm.clip(1.e-8)))[:,None]
        # Refit the radial slope after imposing zero speed at the estimated axis.
        basis = angular(a[None]-loc[:,None], harmonics)
        w = kernel(a,width if harmonics else 1.06)
        wt = basis.transpose(0,2,1)*w
        reg = np.eye(wt.shape[1])*.02
        reg[0,0] = 0.
        coeff = np.linalg.solve(wt@basis+reg,wt@speed[...,None])
        result[:,:,c] = evaluate_amplitude(b,loc,coeff)
    return result


def predict(s, z, style='memory', *, offset=True, amplitude=True, width=1.28, harmonics=True):
    if set(z) != {'x','xm','q','w','sx','sy'} or z['sy'].size or z['sx'].size:
        raise ValueError('unlabelled target required')
    if not s['xm'].all() or not z['xm'].all() or not (s['w']>0).all():
        raise ValueError('incomplete driver or reference layout')
    q, r = s['q'][0], z['q'][0]
    if not (s['q']==q).all() or not (z['q']==r).all():
        raise ValueError('a shared grid is required')
    if (np.abs(q-.5).max(1)<=np.sqrt(.2)/2).any() or (np.abs(r-.5).max(1)>np.sqrt(.2)/2).any():
        raise ValueError('expected a withheld center')
    inv=np.broadcast_to(np.arange(len(q)),s['w'].shape)
    linear=orders(s,inv).astype(bool) & (s['y']>=0).all(axis=(0,1))
    return core(q,r,response(s,z,style),linear & amplitude,offset=offset,width=width,harmonics=harmonics)
