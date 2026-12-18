"""Conditional covariance control for 75 exterior readings.

This is a development-informed analytical prior. Scale ranges reflect
correlation and forecast diagnostics on earlier training sets of three
familiar families. There is no lookup by task, checkpoint or query
batch adaptation. Each trace selects a distribution over the same laws.
"""
from functools import lru_cache
import numpy as np
from evolve import panel
from latent import bank


ARMS = ("Physics", "PhysPlain", "PhysBase")


def _laws(delta):
    x, y, t = delta
    # Discrete coherent modes. Random propagation speed broadens the
    # phase with elapsed time and wavenumber. A decorrelating tail
    # models energy above the retained Fourier grid.
    i, j = np.mgrid[-4:5,-4:5]
    keep = (i>0) | ((i==0) & (j>0))
    ij = np.stack((i[keep],j[keep]))
    k = np.sqrt((ij**2).sum(0))
    phase = np.cos(np.pi/10 * (delta[:2].T @ ij))
    for speed in np.linspace(1.6,5.8,16):
        theta = np.pi/10 * speed * t[:,None] * k
        for power in (3., 5.):
            w = k**-power
            corr = np.cos(theta)*np.exp(-.038*np.abs(t[:,None])*k-.00055*theta**2)
            yield (phase*corr)@(w/w.sum()), .04
    # Resolved traveling waves plus a slowly varying, large-scale field
    # and a short-scale scatter component. Integrate angular directions.
    radius = np.linspace(.05,6.5,60)
    a = np.arange(96)*np.pi/96
    r, inv = np.unique(np.hypot(x,y),return_inverse=True)
    rad = np.cos((r[:,None]*radius)[...,None]*np.cos(a)).mean(-1)[inv]
    envelope = np.exp(-.5*((x*x+y*y)/25.+(.045*t)**2))
    for speed in (.135,.155,.175,.195):
        theta = speed*t[:,None]*radius
        for slope in (.8,1.3):
            w = radius/(.4+radius**2)**slope * np.exp(-.085*radius**2)
            packet = (rad*np.cos(theta)*np.exp(-.075*theta**2))@(w/w.sum())
            for lag in (.35,.55):
                tail = np.exp(-.5*((x*x+y*y)/.12+(lag*t)**2))
                yield .56*packet+.33*envelope+.11*tail,2.e-6
    # Spatially stretched, stratified background with fine-scale
    # transient pulses traveling in both directions. Marginalize a
    # symmetric velocity distribution.
    for u,v in ((x,y),(y,x)):
        for strength in (.25,.55):
            for tau in (.45,.72,1.):
                for length in (1.6,3.2):
                    wide = np.exp(-.5*((u/6.)**2+(v/7.)**2+(.04*t)**2))
                    roll = np.cos(.62*u)*np.exp(-.5*((u/4.)**2+(v/8.)**2+(.06*t)**2))
                    column = np.exp(-.5*((u/.80)**2+(v/length)**2+(.16*t)**2))
                    plume = sum(np.exp(-.5*((u/.45)**2+((v-s*t)/1.38)**2+(.55*tau*t)**2))
                                for s in (-tau,tau))*.5
                    fine = np.exp(-.5*((u/.3)**2+(v/.68)**2+(1.55*tau*t)**2))
                    yield (.17*wide+.13*roll+(.70-strength)*column
                           +strength*(.6*plume+.4*fine)), .002*strength


@lru_cache(2)
def _maps(sites):
    xy = np.reshape(sites,(15,2))
    patch = np.indices((10,10)).reshape(2,-1).T+5
    obs = np.column_stack((np.tile(xy,(5,1)),np.repeat(np.arange(-4,1),15)))
    dst = np.column_stack((np.tile(patch,(2,1)),np.repeat([1,2],100)))
    delta = obs[:,None]-np.vstack((obs,dst))
    pairs, rev = np.unique(delta.reshape(-1,3),axis=0,return_inverse=True)
    models = []
    for v, noise in _laws(pairs.T.astype(float)):
        all_obs = v[rev].reshape(75,275)
        k = all_obs[:,:75]+noise*np.eye(75)
        models.append(bank._condition(k,all_obs[:,75:]))
    return tuple(np.stack(group) for group in zip(*models))


def _mix(z, params, temperature=.5):
    m, p, det = params[:3]
    energy = np.einsum("lij,ij->il",z@p,z)/74.
    log = -.5*temperature*(det+74*np.log(energy.clip(1.e-15)))
    w = np.exp(log-log.max(1,keepdims=True))
    w /= w.sum(1,keepdims=True)
    raw = (z@m).transpose(1,0,2).reshape(len(z),len(m),2,100)
    return np.einsum("il,ilkj->ikj",w,raw),w


def predict(q):
    """Physics uses tempered evidence and separate midpoint/change shrinkage.

    PhysPlain removes shrinkage. PhysBase uses the historical 44 posterior
    mean maps with the new evidence temperature and the same shrinkage
    factors computed by Physics. Raw Trace is a separate external control.
    """
    q = np.asarray(q)
    if q.ndim != 4 or q.shape[1:] != (5,20,20) or not len(q):
        raise ValueError("expected nonempty [B,5,20,20]")
    z = q[:,:,panel.MASK].astype(float).reshape(len(q),75)
    if not np.isfinite(z).all():
        raise ValueError("invalid exterior record")
    mu = z.mean(1,keepdims=True)
    z -= mu
    sites = tuple(np.argwhere(panel.MASK).ravel())
    raw, w = _mix(z,_maps(sites))
    base, _ = _mix(z,bank._bank(sites))
    def regularize(pred):
        center = pred.mean(1,keepdims=True)
        rapid = w[:,:32].sum(1)[:,None,None]
        stretched = w[:,48:].sum(1)[:,None,None]
        spatial = .84+.10*rapid-.15*stretched
        motion = .70+.26*rapid+.23*stretched
        avg = center.mean(2,keepdims=True)
        return avg + (center-avg)*spatial + (pred-center)*motion
    return dict(Physics=regularize(raw)+mu[:,:,None], PhysPlain=raw+mu[:,:,None],
                PhysBase=regularize(base)+mu[:,:,None])
