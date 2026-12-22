"""H11 two-stage measurement policy. See POLICY.md for the information budget."""
from functools import lru_cache
import numpy as np
from candidate import physics
from observatory import design

ARMS = ("Active", "Geometry", "Fixed", "Random")
NAMES = ("Farthest", "Oscillator", "Packet", "Column0", "Column1", "Balanced")
SEED = 811249
CENTER = np.indices((4, 4)).reshape(2, -1).T + 8
GROUPS = (slice(0, 32), slice(32, 48), slice(48, 60), slice(60, 72))


def _history(xy):
    """Time-major, like first.reshape(n,50) and z.reshape(n,75)."""
    return np.column_stack((np.tile(xy, (5, 1)), np.repeat(np.arange(-4, 1), len(xy))))


def _table():
    # The same space-time law bank as the physics predictor. Use a finite
    # signed lookup so candidate changes never require recomputing the laws.
    grid = np.indices((39, 39, 13)).reshape(3, -1) - np.array([[19], [19], [6]])
    cov, noise = zip(*physics._laws(grid.astype(float)))
    if len(cov) != 72:
        raise ValueError("law bank changed")
    return np.stack(cov).reshape(-1, 39, 39, 13), np.asarray(noise)


def _cov(table, a, b):
    delta = a[:, None] - b
    i,j,t = delta.transpose(2, 0, 1)
    return table[..., i+19, j+19, t+6]


def _response(table, a):
    future = np.column_stack((CENTER, np.full(16, 2)))
    return _cov(table, a, future) - _cov(table, a, future-[0,0,1])


def _condition(k):
    """Precision for restricted evidence, flat intercept prior."""
    inv = np.linalg.inv(k)
    u = inv.sum(-1)
    mass = u.sum(-1)
    r = inv - u[..., :, None]*u[..., None, :]/mass[..., None, None]
    ld = np.linalg.slogdet(k)[1] + np.log(mass)
    return inv, u, mass, r, ld


def _gain(v, cross):
    """Trace of the covariance reduction for a linear update."""
    return np.sum(cross * np.linalg.solve(v, cross), axis=(-2, -1))


def _greedy(table, noise, start):
    # Each group proposes a block with a single second-moment approximation.
    # Incremental updates are conditioned on every previous five-frame site.
    chosen = list(start)
    blocks = _history(design.SITES).reshape(5, -1, 3).transpose(1, 0, 2)
    b = blocks.reshape(-1, 3)
    own = _cov(table, blocks[0], blocks[0]) + noise*np.eye(5)
    bd = _response(table, b).reshape(len(blocks), 5, 16)
    for _ in range(5):
        a = _history(design.SITES[chosen])
        aa = _cov(table, a, a) + noise*np.eye(len(a))
        inv,u,mass,_,_ = _condition(aa)
        ba = _cov(table, b, a)
        off = (1 - ba@u).reshape(-1, 5, 1)
        ba = ba.reshape(-1, 5, len(a))
        ad = _response(table, a)
        bb = own - (ba@inv)@ba.transpose(0, 2, 1) + off@off.transpose(0, 2, 1)/mass
        cross = bd - ba@(inv@ad) - off*((u@ad)/mass)
        bb[chosen] = np.eye(5)
        chosen.append(design._argbest(_gain(bb, cross), chosen))
    return chosen


def _layouts(table, noise):
    far = design._farthest()
    start = far[:10]
    plans = [far]
    # Normalize each law by the variance of a true center difference.
    delta = 2*(table[:, 19, 19, 6] - table[:, 19, 19, 7])
    w = np.zeros((4, len(table)))
    for row, group in zip(w, GROUPS):
        row[group] = 1./(delta[group]*len(delta[group]))
    for row in [*w, w.mean(0)]:
        row = row/row.sum()
        k = (row @ table.reshape(len(table), -1)).reshape(table.shape[1:])
        plans.append(_greedy(k, row@noise, start))
    first = design.SITES[sorted(start)]
    layouts = np.stack([design._check(design.SITES[sorted(s)]) for s in plans])
    extra = np.stack([design.SITES[sorted(set(s)-set(start))] for s in plans])
    if len(np.unique(layouts, axis=0)) != len(layouts):
        raise ValueError("duplicate candidate layouts")
    return first, layouts, extra


def _initial(table, noise, sites):
    a = _history(sites)
    k = _cov(table, a, a) + noise[:, None, None]*np.eye(len(a))
    inv,u,mass,r,ld = _condition(k)
    ad = _response(table, a)
    return (r, ld, r@ad), (a, inv, u, mass, ad)


def _extension(table, noise, initial, base, sites):
    a, inv, u, mass, ad = base
    b = _history(sites)
    r = initial[0]
    ab = _cov(table, a, b)
    off_b = 1. - (u[..., None]*ab).sum(1)
    off_d = -(u[..., None]*ad).sum(1)
    den = mass[:, None, None]
    mean_b = r@ab + u[..., None]/den
    projected = ab.transpose(0, 2, 1)@inv
    bb = _cov(table, b, b) + noise[:, None, None]*np.eye(len(b))
    rb = bb - projected@ab + (off_b[..., None]*off_b[:, None])/den
    rd = _response(table, b) - projected@ad + (off_b[..., None]*off_d[:, None])/den
    return mean_b, rb, rd


@lru_cache(maxsize=1)
def _bank():
    table, noise = _table()
    first, layouts, extra = _layouts(table, noise)
    pilot, base = _initial(table, noise, first)
    candidate = [_extension(table, noise, pilot, base, xy) for xy in extra]
    complete = [_initial(table, noise, xy)[0] for xy in layouts]
    for a in (first, layouts, extra):
        a.setflags(write=False)
    return first, layouts, extra, pilot, candidate, complete


def _evidence(x, params):
    """Independent trace evidence and unknown scale for each possible law."""
    r, ld, coeff = params
    z = x.astype(float).reshape(len(x), -1)
    z -= z.mean(1, keepdims=True)
    df = z.shape[1]-1
    e = np.einsum("lij,ij->il", z@r, z).clip(1.e-15)
    logits = -.25*(ld + df*np.log(e/df))
    w = np.exp(logits-logits.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return z, w, e/(df-2), (z@coeff).transpose(1, 0, 2)


def _prediction(x, params):
    _,w,_,d = _evidence(x, params)
    return (w[..., None]*d).sum(1)


def _within(weights, cov):
    return (weights@cov.reshape(len(cov), -1)).reshape(len(weights), *cov.shape[1:])


def _scores(first, pilot, extensions):
    # A common trace normalization keeps absolute scale and the intercept
    # from acting as domain tags. A flat history has no directional evidence.
    z = first.astype(float).reshape(len(first), 50)
    z -= z.mean(1, keepdims=True)
    rms = np.sqrt((z*z).mean(1, keepdims=True))
    z /= np.where(rms>0, rms, 1.)
    z,w,scale,d = _evidence(z, pilot)
    d -= (w[..., None]*d).sum(1, keepdims=True)
    values = []
    for coeff, bb, bd in extensions:
        b = (z@coeff).transpose(1, 0, 2)
        b -= (w[..., None]*b).sum(1, keepdims=True)
        left = (b*w[..., None]).transpose(0, 2, 1)
        v = _within(w*scale, bb) + left@b
        cross = _within(w*scale, bd) + left@d
        values.append(_gain(v, cross)/16.)
    return np.column_stack(values)


def _valid(first):
    first = np.asarray(first)
    if first.ndim!=3 or first.shape[1:]!=(5,10) or not np.isfinite(first).all():
        raise ValueError("expected finite first-stage histories [N,5,10]")
    return first


class Policy:
    def __init__(self, risks):
        self.first,self.layouts,self.extra,self._pilot,self._extensions,_ = _bank()
        self.risks = np.asarray(risks, dtype=float)
        if self.risks.shape!=(len(self.layouts),) or not np.isfinite(self.risks).all():
            raise ValueError("invalid fixed design risks")
        self.fixed = int(np.argmin(self.risks))

    def scores(self, first):
        first = _valid(first)
        if not len(first):
            return np.empty((0,len(self.layouts)))
        return np.concatenate([_scores(first[i:i+128], self._pilot, self._extensions)
                               for i in range(0,len(first),128)])

    def select(self, first, arm):
        first = _valid(first)
        n = len(first)
        if arm=="Geometry":
            return np.zeros(n, dtype=np.int64)
        if arm=="Fixed":
            return np.full(n, self.fixed, dtype=np.int64)
        if arm=="Random":
            return np.random.default_rng(SEED).integers(len(self.layouts), size=n)
        if arm!="Active":
            raise ValueError("unknown policy")
        result = np.argmax(self.scores(first), axis=1)
        result[np.ptp(first.astype(float), axis=(1,2))==0] = self.fixed
        return result

    def acquire(self, x, arm):
        """Read only the pilot and chosen block. Return sorted values, layout IDs."""
        if len(x.shape)!=4 or x.shape[1:]!=(5,20,20):
            raise ValueError("expected [N,5,20,20] histories")
        first = x[:, :, self.first[:,0], self.first[:,1]]
        choice = self.select(first, arm)
        add = self.extra[choice]
        row = np.arange(len(x))[:, None, None]
        t = np.arange(5)[None, :, None]
        block = x[row, t, add[:, None, :, 0], add[:, None, :, 1]]
        if not np.isfinite(block).all():
            raise ValueError("non-finite second-stage observations")
        xy = np.concatenate([np.broadcast_to(self.first,(len(x),10,2)),add], axis=1)
        order = np.argsort(20*xy[:,:,0]+xy[:,:,1], axis=1)
        z = np.concatenate((first,block), axis=2)
        return np.take_along_axis(z,order[:,None],axis=2), choice


def fit(x, y, domains):
    """Learn a fixed competitor from source train only. All arms share its menu."""
    x = np.asarray(x)
    ids = design._domains(domains,len(x))
    truth = design._center(y,len(x))
    _,layouts,_,_,_,complete = _bank()
    risks = []
    for sites, predictor in zip(layouts, complete):
        pred = _prediction(design.read(x,sites), predictor)
        err = ((pred-truth)**2).mean(1)
        energy = (truth**2).mean(1)
        per_domain = [err[ids==s].mean()/max(1.e-20,energy[ids==s].mean())
                      for s in np.unique(ids)]
        risks.append(np.mean(per_domain))
    return Policy(risks)
