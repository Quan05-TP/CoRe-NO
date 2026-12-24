"""A common path law for sparse measurements and predicted inner traces.

There is no archive label. The inventory supplies K *paired* histories
on the same strip, normalized trace evidence and a prior over them.
An action is a function of one such packet. There is no empirical
whitening of an array of challenges during prediction.
"""
from dataclasses import dataclass
import numpy as np
from . import harmonic as H, refraction as V, resolution as R
C = V.C
B = V.B


@dataclass
class Packet:
    trace: np.ndarray       # [n,75] observed
    paths: np.ndarray       # [n,k,160] simulated or inferred
    mass: np.ndarray        # [n,k] positive prior
    error: np.ndarray       # [n,k] trace or withholding mismatch
    point: dict            # named center comparisons, including fallback
    features: np.ndarray    # [n,f] information from the observation fit
    side: np.ndarray       # [n,16,m] extra linear forecasts if applicable

    def __post_init__(self):
        n,k = self.mass.shape
        check = (self.trace.shape==(n,75) and self.paths.shape==(n,k,160) and
                 self.error.shape==(n,k) and self.features.shape[0]==n and
                 self.side.shape[:2]==(n,16) and self.features.ndim==2 and
                 self.side.ndim==3 and "Anchor" in self.point and
                 all(v.shape==(n,16)for v in self.point.values()))
        if not check or np.min(self.mass)<0. or not np.allclose(self.mass.sum(1),1.):
            raise ValueError("layout mismatch")
        if any(not np.isfinite(v).all()for v in (self.trace,self.paths,self.mass,self.error,
                                                self.features,self.side,*self.point.values())):
            raise FloatingPointError("input")

    def weighted(self,q):
        return np.sum(q*self.mass.reshape(self.mass.shape+(1,)*(q.ndim-2)),axis=1)

    def take(self,ix):
        return Packet(self.trace[ix],self.paths[ix],self.mass[ix],self.error[ix],
                      {k:v[ix]for k,v in self.point.items()},self.features[ix],self.side[ix])


def shape(y):
    # [n,...,160] -> [n,...,4 times,5 depths,8 channels]
    h = y.reshape(*y.shape[:-1],4,4,10)
    return np.concatenate([h[...,:5],h[...,::-1][...,:5]],-2).swapaxes(-1,-2)


def combine(q):
    # [n,...,2,8] -> [n,...,16], symmetric ordering even on the top face
    if q.shape[-2:]!=(2,8):
        raise ValueError("destination")
    v = np.concatenate([q[...,:4],q[...,::-1,4:]],-2)
    return v.swapaxes(-2,-1).reshape(*q.shape[:-2],16)


def fold(q):
    # [n,...,4,5,8] -> [n,...,160]
    v = np.concatenate([q[...,:4],q[...,::-1,4:]],-2)
    return v.swapaxes(-2,-1).reshape(*q.shape[:-3],160)


def scales(y):
    u = y.reshape(*y.shape[:-1],4,4)
    a = u.mean((-2,-1),keepdims=True)
    b = u.mean(-2,keepdims=True)-a
    c = u.mean(-1,keepdims=True)-a
    return np.stack([np.broadcast_to(q,u.shape).reshape(y.shape)
                     for q in (a,b,c,u-a-b-c)],-2)


def moments(y):
    # mean, quarter, Nyquist on the four time increments
    a,b,c,d = [y[...,i,:,:] for i in range(4)]
    return .25*(a+b+c+d),.5*((a-c)+1j*(d-b)),.25*(b-a+d-c)


def rms(x):
    return np.sqrt(np.mean(np.abs(x)**2,-1))


def unit(x,s):
    return x/(np.abs(x)+s).clip(1.e-18)


def ratio(a,b):
    return np.log(np.maximum(a,1.e-12)/np.maximum(b,1.e-12)).clip(-5.,5.)


def orient(q,which):
    # Compute a phase transfer AFTER combining the two faces in the
    # transverse frequency basis. Keep the sign of each face distinct.
    n = q.shape
    if which=="pixel":
        return q
    a = q.reshape(*n[:-1],2,4)
    if which=="basis":
        return (a@H.basis()).reshape(n)
    if which=="inverse":
        return (a@H.basis().T).reshape(n)
    raise ValueError(which)


def bridge(p,arm="law"):
    """Partial propagation after eliminating the unknown initial phase.

    Combine the conditional cross-moments near, mid and far. Composition
    through the middle isolates what two adjacent estimates can explain
    from the remaining direct path. Use both representations.
    """
    y = shape(p.paths)
    dc,q,ny = moments(y)
    v = p.weighted(q)
    m = np.sqrt(np.mean(abs(v)**2,(1,2))).clip(1.e-9)[:,None,None]
    out,info = [],[]
    for basis in ("pixel","basis"):
        h = orient(q,basis)
        back = "pixel" if basis=="pixel" else "inverse"
        u = p.weighted(h)
        def cov(a,b): return p.weighted(a*b.conj())
        near = h[:,:,:1]
        mid = h[:,:,2:3]
        far = h[:,:,3:5]
        if arm=="broken":
            near = near[:,::-1]
        if arm=="lateral":
            near = near[...,::-1]
        if arm=="late":
            near = h[:,:,3:4]
        def step(a,b):
            ca = cov(a,a).real
            cb = cov(b,b).real
            z = cov(b,a)
            den = ca+.045*m*m
            rho = z/np.sqrt(den*(cb+.045*m*m))
            return z/den,rho
        t,coh = step(near,far)
        l,lo = step(near,mid)
        r,hi = step(mid,far)
        origin = p.weighted(near)
        direct = t*origin
        transit = r*l*origin
        target = u[:,3:5]
        cir = unit(coh*(lo*hi).conj(),.01)
        # A well-aligned direct path need not be supported by the
        # two segments. Phase disagreement produces a quadrature
        # correction as well as attenuation.
        response = [direct,transit,direct-transit,target*cir,
                    target*abs(coh)**2,target*abs(lo*hi)**2]
        for a in response:
            f = combine(orient(a,back))
            out.extend([f.real,f.imag])
        weight = np.abs(target)**2+.001*m*m
        def summary(a):
            return (a*weight).sum((1,2))/weight.sum((1,2))
        for z in (np.abs(coh),np.abs(lo*hi),cir.real,abs(cir.imag),
                  np.abs(direct-transit)/(abs(target)+m*.2)):
            info.append(summary(z))
    if arm not in ("law","broken","lateral","late"):
        raise ValueError(arm)
    return np.stack(out,-1),np.column_stack(info)


def summary(p):
    v = p.weighted(p.paths)
    a = p.point["Anchor"]
    h = p.paths[...,C]
    u = p.weighted(h)
    r = rms
    pos = r(p.trace-p.trace.mean(1,keepdims=True)).clip(1.e-7)
    signal = r(a).clip(1.e-12)
    spread = np.sqrt(p.weighted(r(h-u[:,None])**2))
    defect = p.weighted(p.error)
    # Use both prior-weighted uncertainty and disagreement with
    # individual fixed controls, to avoid a collapsed posterior
    # being mistaken for a confident decision.
    comp = np.stack(list(p.point.values()),1)
    dev = r(comp-a[:,None])
    rates = [ratio(v0,pos) for v0 in (signal,r(u),r(v),spread,dev.mean(1))]
    rates.extend([ratio(spread,signal),ratio(r(u-a),signal),ratio(dev.mean(1),signal),
                  np.log(.000001+defect),np.log(.000001+p.error.min(1)),
                  np.log(.000001+p.error.std(1)),np.log(np.sum(p.mass*p.mass,1))])
    values = shape(p.paths)
    j,f,m = moments(values)
    fc = f[:,:,3:5]
    for z in (j[:,:,3:5],fc,m[:,:,3:5]):
        power = p.weighted(np.mean(abs(z)**2,(2,3)))
        signal2 = np.mean(abs(p.weighted(z))**2,(1,2))
        rates.extend([ratio(np.sqrt(power),signal),signal2/power.clip(1.e-18)])
    phase = p.weighted(f)
    on = r(phase[:,0])
    off = r(phase[:,4])
    rates += [ratio(off,on),ratio(off,r(a)),ratio(r(p.weighted(h)-a),pos)]
    return np.column_stack(rates),spread,defect


def environment(p,arm="law"):
    z,w,e = summary(p)
    q,m = bridge(p,arm)
    return np.column_stack([z,p.features,m]),q


def segmented(p):
    # Estimate kinematics of changing fronts separately in the two
    # horizontal spatial bands. Infer paths between the three internal
    # levels without projecting onto a pure temporal sinusoid.
    v = shape(p.paths)
    out,signals = [],[]
    for band in ("pixel","basis"):
        y = orient(v,band)
        dn = y[:,:,1:]-y[:,:,:-1]
        for u in (y,dn):
            # Fit a local change ratio between neighboring levels using
            # all predicted increments and proposals. Compute a true
            # cross term before combining proposals.
            near = u[:,:,:,2:4]
            far = u[:,:,:,3:5]
            a = p.weighted((near**2).mean(2))
            b = p.weighted((far**2).mean(2))
            c = p.weighted((near*far).mean(2))
            offset = .08*(a+b).mean((1,2),keepdims=True)+1.e-19
            g = c/(a+offset)
            confidence = c/np.sqrt((a+offset)*(b+offset))
            t = p.weighted(near[:,:,-1])
            local = p.weighted(far[:,:,-1])
            for r in (g*t,confidence*local,confidence**2*local):
                out.append(combine(orient(r,"pixel"if band=="pixel"else "inverse")))
            signals += [confidence.mean((1,2)),np.abs(confidence).mean((1,2))]
    return np.stack(out,-1),np.column_stack(signals)


def basics(p):
    y = shape(p.weighted(p.paths))
    a,b,c,d = [y[:,i] for i in range(4)]
    lo = d[:,3:5]
    slope = d-c
    curvature = d-2*c+b
    q = moments(y)[1]
    fields = [lo,slope[:,3:5],curvature[:,3:5],(a-b)[:,3:5],q.real[:,3:5],
              q.imag[:,3:5],d[:,2:4]-lo,d[:,1:3]-lo,slope[:,2:4]]
    return np.stack([combine(v)for v in fields],-1)


def normalize(z,stats=None):
    if stats is None:
        stats = z.mean(0),z.std(0).clip(.04)
    return ((z-stats[0])/stats[1]).clip(-3.,3.),stats


def design(p,stats=None,arm="Directed"):
    a = p.point["Anchor"]
    if arm=="Base":
        return a,np.empty((*a.shape,0)),None
    b = np.stack(list(p.point.values()),-1)
    if arm in ("Pool","Modes"):
        u = b if arm=="Pool" else V.compress(b)
        return a,u,None
    side = p.side
    z,w,e = summary(p)
    u,st = normalize(np.column_stack([z,p.features]),stats)
    anchor = a[...,None]*u[:,None,:]
    g = np.concatenate([b,side,anchor],-1)
    if arm=="Features":
        return a,g,st
    kin = basics(p)
    inputs = [g,V.compress(kin)]
    if arm=="Kinetic":
        return a,np.concatenate(inputs,-1),st
    h,t = segmented(p)
    inputs.append(V.compress(h))
    inputs.append(a[...,None]*t[:,None,:])
    if arm=="Steps":
        return a,np.concatenate(inputs,-1),st
    tag = {"Directed":"law","Permuted":"broken","Reflected":"lateral","NearOnly":"late"}[arm]
    q,m = bridge(p,tag)
    inputs.extend([V.compress(q),a[...,None]*m[:,None,:]])
    return a,np.concatenate(inputs,-1),st


def weighted(a,b,y,penalty=.001,rounds=6,relative=.0):
    """Same IRLS convention as directions.optimize, bounded memory."""
    n,t,k = b.shape
    amp = rms(y)
    scale = np.maximum(amp,.08*np.median(amp)+1.e-12)
    weight = (scale/scale.mean()).clip(.08,12.)**(-relative)
    r = (y-a).copy()
    target = y-a
    theta = np.zeros(k)
    for _ in range(rounds):
        errors = np.sqrt((r*r).mean(1)+(.055*scale)**2)
        w = weight/errors
        w = np.sqrt(w/w.mean())
        mat = np.zeros((k,k))
        vec = np.zeros(k)
        for l in range(0,n,256):
            s = slice(l,l+256)
            h = (b[s]*w[s,None,None]).reshape(-1,k)
            e = (target[s]*w[s,None]).ravel()
            mat += h.T@h
            vec += h.T@e
        mat[np.diag_indices(k)] += max(penalty*(amp@amp)*t,1.e-16)
        theta = np.linalg.solve(mat,vec)
        r = target-b@theta
    return theta
