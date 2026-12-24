"""Sparse conditional inversion in a common low-complexity response library.

Estimate latent causes using outer measurements. Score and propagate
alternative explanations independently on every query. The dense dictionary
is needed only for initialization, not for the subsequent profile.
"""
from functools import lru_cache
import numpy as np
from . import resonance as R, mixture as M


def dictionary(n=19,widths=(2.,4.,5.75)):
    along = np.linspace(0.,R.N-1,n)
    return np.array(np.meshgrid(widths,along,along,indexing="ij")).reshape(3,-1).T[:,[1,2,0]]


def sample(k,n=19,widths=(2.,4.,5.75)):
    """[locations and widths, readings] at one clock."""
    g,_ = M.pulse_prior(n,widths)
    return np.concatenate([(v@k@v.T).reshape(len(k),-1).T for v in g],0)


def greedy(x,v,natoms=3,rule="unit",ridge=1.e-3):
    """Find a feasible combination. v contains only observed coordinates."""
    if v.shape[1]!=x.shape[1] or rule not in ("unit","match","semi","profile"):
        raise ValueError("observations")
    # Penalty keeps the unconstrained matched filter from selecting
    # essentially unobservable causes. Derive a query-specific factor
    # once, or leave it fixed when the unit-height prior is appropriate.
    energy = np.sum(v*v,axis=1)
    regular = np.maximum(energy+np.median(energy)*ridge,1.e-14)
    scale = (np.sum(x*x,axis=1)/(natoms*np.median(regular))).clip(.001,1.e4)**.5
    if rule=="unit":
        scale = np.ones(len(x))
    if rule=="profile":
        v0 = v
        z0 = x
        cov = v.T@v/len(v)
        p = np.linalg.inv(np.linalg.cholesky(cov+np.trace(cov)*ridge*np.eye(len(cov))/len(cov))).T
        x = z0@p
        v = v0@p
        regular = np.sum(v*v,axis=1).clip(1.e-14)
        scale = np.ones(len(x))
    ids = []
    y = x.copy()
    for _ in range(natoms):
        dot = y@v.T
        if rule=="match":
            rank = dot/regular**.5
        else:
            rank = 2.*dot/scale[:,None]-regular
        choice = rank.argmax(axis=1)
        ids.append(choice)
        a = dot[np.arange(len(y)),choice]/regular[choice] if rule=="match" else scale
        y -= a[:,None]*v[choice]
    return np.stack(ids,1)


@lru_cache(None)
def observer(mode,edge=2):
    grid = R.plan(mode)
    mu,inv = np.unique(grid[:,2],return_inverse=True)
    # Reindex directed receiver pairs by time and cell.
    i,j,t = grid.T
    i0,i1 = np.unique(i,return_inverse=True)
    j0,j1 = np.unique(j,return_inverse=True)
    p,q = R.spectrum(boundary=edge)[1:]
    b = R.pixel()@p
    return mu,inv,i1,j1,b[i0],b[j0],q


def transform(a):
    """Displacements and analytic derivatives of a 2D radial pulse."""
    pos,width = a[:,:,:2],a[:,:,2]
    z = np.arange(R.N)-pos[:,:,:,None]
    u = z/width[:,:,None,None]
    normal = np.exp(-.5*u*u)
    t = normal/width[:,:,None,None]
    return np.stack([normal,t*u,t*u*u],-2)


def field(x,c,mode,edge=2,damping=25.,origin=27,get_jac=True):
    """Evaluate all selected outer rows and the predicted center change.

    x is [batch, atoms, (x,y,width)]. Include speed as the last
    coordinate of each per-sample Jacobian. Damping is constant here.
    """
    mu,inv,i,j,b1,b2,q = observer(mode,edge)
    h = transform(x)@q.T
    t = origin+mu
    lag = t[None,:]
    speed = np.atleast_1d(c).astype(float)[:,None]
    if len(speed)!=len(x):
        raise ValueError("batch")
    def coeff(value):
        z = R.oscillator(value,damping,lag,edge)
        z[:,-1] -= R.oscillator(value[:,0],damping,t[-1]-1,edge)
        return z
    r = coeff(speed)
    # Fast matmul shares the k_y contraction across all requested
    # offsets along each column and across derivative channels.
    def columns(a,b):
        return (a[:,:,:,None,:]*b[None,None,None]).reshape(len(a),-1,R.N)
    hx = columns(h[:,:,0],b1)
    hy = columns(h[:,:,1],b2)
    def select(p,d,idx,s):
        u = p.reshape(len(p),x.shape[1],3,d,R.N)[:,:,s]
        return u[:,:,idx]
    def calc(r,a,b):
        # Collapse the modal index before selecting time/receiver pairs.
        h0 = select(hx,len(b1),i,a)
        v = hy.reshape(len(x),x.shape[1],3,len(b2),R.N)[:,:,b].reshape(len(x),-1,R.N)
        z = r@v[:,None].swapaxes(-2,-1)
        z = z.reshape(len(x),len(mu),R.N,x.shape[1],len(b2))
        vals = z[:,inv,:,:,j].transpose(1,3,0,2)
        return np.einsum("nkfs,nkfs->nkf",h0,vals)
    y = calc(r,0,0).sum(1)
    if not get_jac:
        return y
    delta = .001
    dr = (coeff(speed+delta)-coeff(speed-delta))/(2*delta)
    dx = calc(r,1,0)
    dy = calc(r,0,1)
    dw = calc(r,2,0)+calc(r,0,2)
    dc = calc(dr,0,0).sum(1,keepdims=True)
    jtheta = np.stack([dx,dy,dw],axis=2).reshape(len(x),-1,len(y[0]))
    return y,np.concatenate([jtheta,dc],1)

def joint(x,obs0,c0,mode,edge=2,steps=14,damping=25.,origin=27,fit_drag=False):
    """Levenberg-Marquardt. Every direction and accepted update uses X only."""
    if x.shape!=(len(obs0),75):
        raise ValueError("75 scalar readings")
    n,k = obs0.shape[:2]
    p = np.column_stack([obs0.reshape(n,-1),c0]).astype(float)
    scale = np.tile(np.array([4.,4.,2.]),k).tolist()+[6.]
    lo = np.tile([-.25,-.25,1.125],k).tolist()+[60.]
    hi = np.tile([63.25,63.25,7.5],k).tolist()+[596.]
    if fit_drag:
        p = np.column_stack([p,np.broadcast_to(damping,(n,))])
        scale += [20.]
        lo += [0.]
        hi += [90.]
    mu = np.full(n,.028)
    dp = np.zeros_like(p)
    best = np.zeros((n,91))
    accepted = np.zeros(n,dtype=int)
    loss = np.full(n,np.inf)
    for t in range(steps+1):
        probe = np.clip(p+dp, lo, hi)
        drag = probe[:,3*k+1] if fit_drag else damping
        y,j = fast(probe[:,:3*k].reshape(n,k,3),probe[:,3*k],mode,edge,drag,origin,fit_drag=fit_drag)
        residual = x-y[:,:75]
        cost = np.sum(residual**2,axis=1)
        keep = cost<loss
        best[keep] = y[keep]
        loss[keep] = cost[keep]
        p[keep] = probe[keep]
        mu = np.clip(mu*np.where(keep,.44,5.),.00001,1.e3)
        accepted += keep
        if t==steps:
            break
        j = j[:,:,:75]*np.array(scale)[None,:,None]
        if not t:
            jac = j
        else:
            jac[keep] = j[keep]
        r = x-best[:,:75]
        gram = jac@jac.transpose(0,2,1)
        right = np.einsum("bij,bj->bi",jac,r)
        eye = np.arange(gram.shape[1])
        diag = gram[:,eye,eye]
        gram[:,eye,eye] += mu[:,None]*(diag+.02*diag.mean(axis=1,keepdims=True)+1.e-13)
        change = np.linalg.solve(gram,right[...,None])[...,0]
        dp = change*scale/np.linalg.norm(change,axis=1,keepdims=True).clip(1.)
    return best,p,loss,accepted


def project(x,mode,b=2,rule="profile",speeds=None,damping=25.,atoms=(2,3),jitter=.0001,
            steps=12,n=19,widths=(2.,4.,5.75),start=27,chunk=6,fit_drag=True):
    """One pass over a library for all queries. Only top proposal seeds the fit."""
    if speeds is None:
        speeds = np.arange(97.,562.,3.)
    scores,p,v = M.evidence(x,R.plan(mode),speeds,damping,jitter,b,start)
    y,q,u,w = M.average(p,scores[:,:,0],v)
    initial = dictionary(n,widths)
    c0 = np.array(speeds)[scores[:,:,0].argmax(1)]
    seed = np.zeros((len(x),max(atoms),3))
    for c in np.unique(c0):
        i = c0==c
        dictionary_x = sample(R.kernels(c,damping,R.plan(mode)[:75],b,start),n,widths)
        ids = greedy(x[i],dictionary_x,max(atoms),rule)
        seed[i] = initial[ids]
    runs = []
    for k in atoms:
        rows = []
        for idx in range(0,len(x),chunk):
            s = slice(idx,idx+chunk)
            rows.append(joint(x[s],seed[s,:k],c0[s],mode,b,steps,damping,start,fit_drag))
        candidate,params,energy,accepted = map(np.concatenate,zip(*rows))
        runs.append(dict(vector=candidate[:,75:],error=energy,params=params,accepted=accepted))
    idx = np.stack([r["error"] for r in runs],1).argmin(1)
    def best(field):
        return np.stack([r[field]for r in runs],1)[np.arange(len(x)),idx]
    mismatch = best("error")/np.sum(x*x,axis=1).clip(1.e-14)
    return dict(regression=y,risk=q,initial_speed=c0,score=scores[:,:,0].max(1),
                vector=best("vector"),mismatch=mismatch,atoms=np.array(atoms)[idx],seed=seed),runs

def integral(value,damping,frames,edge):
    """Green function, analytic derivatives w.r.t. speed and damping.

    The only zero frequencies on this stencil are constant-in-time
    modes. Nonzero modes must be underdamped for this fast path.
    """
    r = R.spectrum(boundary=edge)[0].reshape(-1)
    c,k = np.broadcast_arrays(np.asarray(value,dtype=float),np.asarray(damping,dtype=float))
    a = (c.reshape(-1,1)*R.N*R.H)**2*r
    b = (.5*R.H)*k.reshape(-1,1)
    t = np.asarray(frames,dtype=float)[None,:,None]
    f = a-b*b
    if np.any((f<=0)&(r>0)):
        raise ValueError("overdamped outside inversion domain")
    w = np.sqrt(np.where(r==0,1.,f))[:,None]
    z = w*t
    sin = np.sin(z)/w
    cos = np.cos(z)
    beta = b[:,None]
    damp = np.exp(-t*beta)
    y = damp*(cos+beta*sin)
    dw = damp*(-t*sin+beta*(t*cos-sin)/(w*w))
    dc = dw*(a/c.reshape(-1,1))[:,None]
    dk = .5*R.H*(damp*sin-t*y-beta*dw)
    y[:,:,r==0] = 1.
    dk[:,:,r==0] = 0.
    def shape(v):
        v[:,-2] -= v[:,-1]
        return v[:,:-1].reshape(len(c),-1,R.N,R.N)
    return tuple(map(shape,(y,dc,dk)))


def fast(x,c,mode,edge=2,damping=25.,origin=27,get_jac=True,fit_drag=False):
    mu,inv,i,j,b1,b2,q = observer(mode,edge)
    h = transform(x)@q.T
    t = np.r_[origin+mu,origin+1]
    r,dc,dk = integral(c,damping,t,edge)
    n,k = x.shape[:2]
    left = (h[:,:,0,:,None,:]*b1).transpose(0,2,1,3,4)
    right = (h[:,:,1,:,None,:]*b2).transpose(0,2,1,3,4)
    def apply(m,blocks=1):
        buf = right[:,:blocks].reshape(n,blocks*k*len(b2),R.N)
        v = (m@buf[:,None].swapaxes(-2,-1)).reshape(n,len(mu),R.N,blocks,k,len(b2))
        return v[:,inv,:,:,:,j].transpose(1,3,4,0,2)
    def dot(a,u):
        return np.einsum("nkfs,nkfs->nkf",left[:,a,:,i].transpose(1,2,0,3),u)
    work = apply(r,3 if get_jac else 1)
    base = work[:,0]
    y = dot(0,base).sum(1)
    if not get_jac:
        return y
    dx = dot(1,base)
    dy = dot(0,work[:,1])
    dw = dot(2,base)+dot(0,work[:,2])
    da = dot(0,apply(dc)[:,0]).sum(1,keepdims=True)
    rows = [np.stack([dx,dy,dw],axis=2).reshape(n,-1,y.shape[1]),da]
    if fit_drag:
        rows.append(dot(0,apply(dk)[:,0]).sum(1,keepdims=True))
    return y,np.concatenate(rows,axis=1)
