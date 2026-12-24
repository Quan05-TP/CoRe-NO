"""Innovation transport on a common library, before fitting a decision.

For wave candidates a row contains an exterior residual, a proposal for
the local arrival and the strip through which it propagated. In the
thermal case use leave-region-out paths, the held readings and their
counterfactual estimates. No correction sees outcomes at evaluation.
"""
from pathlib import Path
import numpy as np
from functools import lru_cache
from . import paths as P, relay as R, arrival as A, instruments as I
from . import harmonic as H, directions as D, defect as G
B = I.B
CENTER = I.A.CORE


def stored(root,mode,fold,n):
    x,z,ids = P.sample(root,mode,fold,n)
    r = P.read(root/"paths"/mode/fold,x)
    return x,r,z,ids


def varying(x,r,mode):
    h = H.describe(x,r,mode)
    a,b = D.baseline(h)
    u = a.sum(1)
    v = b.sum(1)
    f = r["fit"]
    i = np.arange(len(x))
    best = f[i,f[:,:,3].argmin(1),8:]
    base = dict(Linear=v,First=f[:,0,8:],MinResidual=best,Inverse=u,Half=.5*(u+v),
                Fixed=.8*u+.2*v,Uniform=f[:,:,8:].mean(1))
    z = x.astype(float)
    trace = r["traces"].astype(float)
    return h,base,trace,z


def heat(x,r,mode):
    # Use the unmasked profile as the reference. The six leave-out
    # values give hypotheses about what the measurement changed.
    held = r["held"][:,:I.NR].astype(float)
    tr = r["test"][:,:I.NR].astype(float)
    z = x.astype(float)
    primary = r["Profile"].astype(float)
    direct = r["Direct"].astype(float)
    drop = r["Drop"].astype(float)
    coupled = r["Couple"].astype(float)
    c = coupled.mean(1)
    a = primary.mean(1)
    b = drop.mean(1)
    d = direct.mean(1)
    n = len(x)
    mask = I.mask(mode)[1:-1]
    weights = mask.sum(1).astype(float)/mask.sum()
    w = np.broadcast_to(weights,(n,I.NR))
    # A candidate is the complete profile plus a directional
    # extrapolation of its masked reconstruction. Centering across
    # directions makes the first moment the standard profile mixture.
    innovation = c[:,None]-held
    reference = (a+b+c)/3.
    v = reference[:,None]+innovation-(w[...,None]*innovation).sum(1,keepdims=True)
    range_ = np.std(z,axis=1).clip(1.e-8)
    err = (z[:,None]-tr)/range_[:,None,None]
    m = mask.sum(1)[None,:]
    amount = np.sqrt((err**2).sum(2)/m)
    ratio = H.magnitude(innovation)/H.magnitude(c).clip(1.e-8)[:,None]
    lev = np.stack([w,amount,err.sum(2)/m,H.direction(innovation,c[:,None]),
                    ratio,H.direction(innovation,a[:,None]),H.direction(innovation,b[:,None]),
                    H.direction(innovation[...,CENTER],d[:,None])],axis=2)
    level = z.mean(1,keepdims=True)
    raw = H.pressure(z-level,tr-level[:,None],mode)
    cross,groups,q = H.geometry(v,w,d)
    h = dict(evidence=lev,alignment=raw,transport=cross,modal=groups,field=q,anchor=H.divide(d),
             weight=w,full=v)
    base = dict(Direct=direct[:,0],Profile=primary[:,0,CENTER],
                Orbit=d,PathMean=a[:,CENTER],Drop=b[:,CENTER],Couple=c[:,CENTER],
                Fixed=.8*reference[:,CENTER]+.2*d,Uniform=(3.*reference[:,CENTER]+d)/4.,
                PilotOnly=r["held"][:,-1,CENTER].astype(float))
    return h,base,tr-level[:,None],z-level


def library(x,r,mode,domain):
    if domain=="heat":
        return heat(x,r,mode)
    if domain=="varying":
        return varying(x,r,mode)
    raise ValueError(domain)


@lru_cache(None)
def pairs(mode):
    # q coordinates map a face at a measured site into receiver order.
    i,j,t = B.geometry(mode)[0].T
    idx = {(x,z,u):r for r,(x,z,u) in enumerate(zip(i,j,t))}
    xs,zs = np.indices((4,4)).reshape(2,16)
    v = []
    for a in (4,15):
        c = []
        for u in (0,-1):
            c.append([idx[x+8,a,u] for x in xs])
        v.append(c)
    s = np.stack([3.5-zs,zs+.5],0)/4.
    return np.asarray(v),s


def outer(values,mode):
    # Never interpret a distance as a time. Fit a delay only through
    # available neighboring snapshots of the same physical location.
    idx,w = pairs(mode)
    a = values[...,idx]
    return np.stack([a[...,:,0,:],a[...,:,0,:]-a[...,:,1,:]],-1)


def conjugate(v):
    # A complex inner product of the estimated deep and shallow
    # quarter-frequency modes, along both inward faces.
    f = H.harmonic(v)
    u = f[...,:,:4]
    w = f[...,4:]
    q = np.stack([u.swapaxes(-1,-2),w.swapaxes(-1,-2)],-3)
    # [n,k,face,x,depth] with face 1 in inward order
    a = q[...,0:1]
    d = q[...,3:5]
    return d*a.conj()


def phasors(v):
    # Put both possible origins in the same 16-action order.
    q = H.harmonic(v)
    a = np.concatenate([q[...,3:5,:4],q[...,4:2:-1,4:]],axis=-2)
    d = a.swapaxes(-1,-2).reshape(*v.shape[:-1],16)
    r = q[...,0,:].reshape(*v.shape[:-1],2,4,1)
    c = np.broadcast_to(r,(*r.shape[:-1],4)).reshape(*r.shape[:-2],16)
    return d[...,None,:]*c.conj(),d,c


def normed(z):
    # Unit-free. Preserve a downweighting of small phases, relative
    # to the RMS over space of this same episode and candidate.
    a = np.abs(z)
    return z/(a+.12*np.sqrt((a*a).mean(-1,keepdims=True))+1.e-20)


def horizontal(y):
    q = y.reshape(*y.shape[:-1],4,4)
    u = q.mean(-2,keepdims=True)
    return np.broadcast_to(u,q.shape).reshape(y.shape)


def transmission(x,tr,h,mode):
    # All outputs [n,16,p]. First compare the exterior defect to
    # the fitted surface. Then carry its quadratures via a local
    # transfer coefficient and a coarse-scale analogue. No true depth.
    w = h["weight"]
    v = h["full"]
    e = outer(x[:,None]-tr,mode)
    r = outer(tr,mode)
    signal = np.sqrt((x*x).mean(1))[:,None,None,None].clip(1.e-8)
    dt = e[...,1]
    val = e[...,0]
    obs = val+1j*dt
    carrier = r[...,0]+1j*r[...,1]
    phi,d,y = phasors(v)
    a = normed(phi)
    mag = (np.abs(y)+.2*signal)
    lever = .5*np.abs(d[...,None,:])/mag
    local = .5*d[...,None,:]*carrier.conj()/(np.abs(carrier)**2+.2*signal**2)
    w0 = pairs(mode)[1]
    def tofields(q):
        f = np.einsum("nk,nkfd,fd->nd",w,q,w0,optimize=True)
        return np.stack([f.real,f.imag],-1)
    slow = horizontal(obs)
    carry = a*lever
    result = []
    for k in (obs,slow):
        result += [tofields(carry*k),tofields(local*k)]
    phase = obs*carrier.conj()/(np.abs(carrier)**2+.15*signal**2)
    # Perturbations parallel and orthogonal to the local fitted trace
    # supply distinct energy and time perturbations of the deep wave.
    for t in (phase.real,phase.imag):
        result.append(tofields(.5*d[...,None,:]*t))
    # Cross an observed exterior error with derivatives of the
    # candidate trajectory. This is a trial basis for a correction.
    vel = G.gradients(v)
    ampl = (dt/signal).clip(-3.,3.)
    drift = (val/signal).clip(-3.,3.)
    def realfield(q):
        return np.einsum("nk,nkfd,fd,nkdt->ndt",w,q,w0,vel[...,[1,3,4,5]],optimize=True)
    flows = [realfield(t)for t in (ampl,drift,horizontal(ampl),horizontal(drift))]
    result = np.concatenate(result,-1)
    flow = np.concatenate(flows,-1)
    return result,flow
