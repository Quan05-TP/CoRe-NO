"""Geometry-conditioned non-local response extension on a shared query cloud.

One observed-data inverse problem for all systems. The design uses only support
traces, their sparse fields, and unlabeled target traces and coordinates. The
query cloud must be supplied as a set. Different query points can change which
spatial priors are supported. No equation identity or channel index is required.
"""
import numpy as np
from scipy.spatial.distance import cdist

from .shared_center import support_laws


def checked(s, z):
    if set(z) != {'x', 'xm', 'q', 'w', 'sx', 'sy'} or z['sy'].size or z['sx'].size:
        raise ValueError('zero target observations required')
    if not len(z['q']) or not np.all(z['q'] == z['q'][0]):
        raise ValueError('complete shared target point cloud required')
    for d in (s, z):
        if not np.all(d['xm']) or not np.all(d['w'] > 0) or d['x'].shape[1] < 6:
            raise ValueError('expected complete compact samples')
        if not np.isfinite(d['q']).all() or not np.isfinite(d['x']).all():
            raise ValueError('non-finite input')
    if not np.isfinite(s['y']).all() or s['y'].shape[:2] != s['q'].shape[:2]:
        raise ValueError('invalid measured values')


def gap_evidence(r):
    """Accept a gap only when its endpoints and density contrast persist.

    Neither a thin cloud nor an empty exterior margin counts as a barrier.
    The gap is a spatial hypothesis. Coordinate censoring can give exactly
    the same evidence as an internal solid.
    """
    z = 2.*np.unique(np.asarray(r, float), axis=0)-1.
    found = []
    for j in (0, 1):
        tang = np.abs(z[:, 1-j])
        for frac in (.5, .625, .75, .875):
            use = tang <= np.quantile(tang, frac)
            t = np.unique(z[use, j])
            if len(t) < 16:
                continue
            d = np.diff(t)
            k = int(np.argmax(d))
            if min(k, len(t)-k-2) < 3:
                continue
            lo, hi = t[k:k+2]
            ratio = d[k]/np.median(d)
            if ratio < 12.:
                continue
            # A mesh clustered along the boundaries of a slit is stronger
            # evidence than a single irregular spacing on a smooth cloud.
            left = (z[use, j] >= lo-.1*d[k]) & (z[use, j] <= lo)
            right = (z[use, j] <= hi+.1*d[k]) & (z[use, j] >= hi)
            if min(left.sum(), right.sum()) < 3:
                continue
            found.append((j, lo, hi, ratio, tang.max()))
    for axis in (0, 1):
        rows = np.array([v[1:] for v in found if v[0] == axis])
        if len(rows) < 3:
            continue
        lo, hi, contrast, extent = np.median(rows, axis=0)
        scatter = np.max(np.ptp(rows[:, :2], axis=0))/(hi-lo)
        if scatter > .2 or extent <= 0.:
            continue
        sign = 1. if lo+hi >= 0. else -1.
        l, h = sorted((sign*lo, sign*hi))
        return dict(axis=axis, sign=sign, left=float(l), right=float(h),
                    extent=float(extent), contrast=float(contrast),
                    consistency=len(rows)/4., scatter=float(scatter))
    return None


def coordinates(q, geo):
    j = geo['axis']
    v = np.asarray(q, float)*2.-1.
    return np.column_stack([geo['sign']*v[:, j], v[:, 1-j]])


def memory_basis(s, z, memory=True):
    """Multiscale causal quadrature, removing redundant time information."""
    n = len(s['x'])
    x = np.vstack([d['x'][:, :, 2:].astype(float) for d in (s, z)])
    m = x.shape[1]
    endpoints = x[:, -1]
    level = np.where(endpoints[:n].std(0) > 1e-6, endpoints, x.mean(1))
    lagged = []
    for fraction in (1./12., 2./12., 3./12.):
        d = max(1, round(m*fraction))
        recent = x[:, -d-1:]
        previous = x[:, -2*d-1:-d]
        lagged.append(np.stack([(u[:, 1:]+u[:, :-1]).mean(1)*.5
                                for u in (recent, previous)]))
    spans = np.mean(lagged, axis=0)
    feats = []
    kept = 0
    for j in range(x.shape[2]):
        y = level[:, j]
        u = y[:n].std()
        if u < 1e-6:
            continue
        a = np.column_stack([y, spans[:, :, j].T])
        b = a[:n]-a[:n].mean(0)
        energy = (b*b).sum(0)
        align = (b[:, :1]*b[:, 1:]).sum(0)**2
        residual = (energy[1:]-align/energy[0]).clip(0.)
        informative = residual.sum() > 1.e-3*energy[0]
        if informative:
            # Keep the same scale in the memory-removal control.
            norm = np.abs(y[:n]).mean().clip(1.e-8)
            feats.append((a if memory else a[:, :1])/norm)
            kept += int(memory)
        else:
            feats.append(((y-y[:n].mean())/u)[:, None])
    dim = sum(e.shape[1] for e in feats)
    ones = np.ones((len(x), 1))
    a = np.column_stack([ones]+[f/np.sqrt(max(1., len(feats))) for f in feats])
    # Half-vectorization of the degree-two polynomial kernel.
    i, j = np.triu_indices(a.shape[1])
    phi = a[:, i]*a[:, j]*np.sqrt(1.+(i != j))
    return phi[:n], phi[n:], dict(drivers=dim, dynamic=kept)


def response_fit(s, z, memory=True, pool=True):
    """Ridge coupling of per-site maps around an estimated rank-one response.

    Each iteration fits an exterior template and a driver response by alternating
    weighted least squares. A separate residual regression allows individual
    locations to depart from the template. Only measured entries enter either fit.
    """
    q, inv = np.unique(s['q'].reshape(-1, 2), axis=0, return_inverse=True)
    q = q.astype(float)
    n, m, c = s['y'].shape
    inv = inv.reshape(n, m)
    mask = np.zeros((n, len(q)))
    obs = np.zeros((n, len(q), c))
    i = np.arange(n)[:, None]
    mask[i, inv] = 1.
    obs[i, inv] = s['y'].astype(float)
    if mask.sum() != n*m or mask.sum(0).min() < 4:
        raise ValueError('expected unique sites measured on at least four objects')
    F, G, info = memory_basis(s, z, memory)
    mu = obs.sum(0)/mask.sum(0)[:, None]
    laws = support_laws(s, q, inv, mu)
    w = np.exp(-np.minimum((np.linalg.norm(q-.5, axis=1)/.32)**6, 25.))
    w /= w.sum()
    lam = .001
    gram = np.einsum('ns,ni,nj->sij', mask, F, F)
    cross = np.einsum('nsc,ni->sic', obs, F)
    eye = np.eye(F.shape[1])
    template = np.zeros_like(cross)
    if pool:
        for j in range(c):
            Y, b = obs[:, :, j], mu[:, j]
            floor = max(.1*np.mean(b**2), 1.e-16)
            for _ in range(8):
                wt = w/np.maximum(b*b, floor)
                H = F.T@((mask@(wt*b*b))[:, None]*F)
                rhs = F.T@(Y@(wt*b))
                u = np.linalg.solve(H+lam*eye, rhs)
                f = F@u
                b = (f@Y)/((f*f)@mask).clip(1.e-10)
            template[:, :, j] = b[:, None]*u
    coef = np.linalg.solve(gram+lam*eye, cross+lam*template)
    values = np.einsum('ki,sic->ksc', G, coef, optimize=True)
    return q, values, mu, laws, info


def local_ridge(X, weights, reg):
    T = X.T * weights
    return np.linalg.solve(T@X+np.diag(reg), T)


def core_continuation(q, r, field, amplitude, *, shift=True, angular=True, fixed=False,
                      modes=True):
    """Stable interior Taylor reconstruction with a displaced amplitude zero."""
    a, b = 4.*(q-.5), 4.*(r-.5)
    def design(t):
        return np.column_stack((np.ones(len(t)), np.sum(t*t, axis=1), t))
    radius = np.linalg.norm(a, axis=1)
    w = np.exp(-np.minimum((radius/1.35)**6, 30.))
    X, Z = design(a), design(b)
    # A fourfold harmonic represents the first square-symmetric departure
    # from an isotropic center. Shrink unobserved higher powers toward zero.
    def enrich(t, design0):
        u, v = t.T
        rr = u*u+v*v
        return np.column_stack([design0, rr*rr-8.*u*u*v*v, u*v, rr*rr])
    extra = [1., 1., 1.] if modes else []
    P = local_ridge(enrich(a, X) if modes else X, w,
                    [0., 1.e-8, .3, .3]+extra)
    output = (enrich(b, Z) if modes else Z)@(P@field)
    # A fixed total prior weight strengthens relative to the observed
    # information if angular coverage is sparse or concentrated.
    reg = 2. if not fixed else .1
    T = local_ridge(X, w, [0., 1.e-8, reg, reg])
    for j in np.flatnonzero(amplitude):
        h = field[:, :, j].clip(0.)
        coeff = (h*h)@T.T
        loc = -.5*coeff[:, 2:]/coeff[:, 1:2].clip(1.e-8)
        norm = np.linalg.norm(loc, axis=1)
        loc *= np.minimum(1., .25/norm.clip(1.e-8))[:, None] if shift else 0.
        def amplitude_basis(t):
            u = t[None]-loc[:, None]
            x, y = u[..., 0], u[..., 1]
            d = np.linalg.norm(u, axis=2)
            if not angular:
                return d[..., None]
            return np.stack([d, d**3, ((x*x-y*y)**2-4.*x*x*y*y)/d.clip(1.e-12),
                             (4.*x*y*(x*x-y*y))/d.clip(1.e-12)], axis=-1)
        A, B = amplitude_basis(a), amplitude_basis(b)
        WT = A.transpose(0, 2, 1)*w
        R = np.eye(A.shape[2])*.02
        R[0, 0] = 1.e-12
        gamma = np.linalg.solve(WT@A+R, WT@h[:, :, None])
        output[:, :, j] = (B@gamma)[:, :, 0].clip(0.)
    return output


def mirror_map(a, b, axis, odd, length, ridge=.04):
    """Minimum RKHS-norm parity continuation, with a constant offset when even."""
    mirrored = a.copy()
    mirrored[:, axis] *= -1.
    def k(u):
        d1 = cdist(u, a, 'sqeuclidean')
        d2 = cdist(u, mirrored, 'sqeuclidean')
        return np.exp(-.5*d1/length**2) + (-1. if odd else 1.)*np.exp(-.5*d2/length**2)
    op = np.linalg.solve(k(a)+np.eye(len(a))*ridge, k(b).T).T
    if not odd:
        op += (1.-op.sum(1, keepdims=True))/len(a)
    return op


def coupling(s, inv, w, linear):
    """Find the output channels with approximately quadratic sensitivity."""
    y = s['y'].astype(float)
    x = np.log(np.maximum(np.abs(y), np.abs(y).max((0,1)).clip(1.e-12)*1.e-10))
    for j in range(len(w)):
        sel = inv == j
        x[sel] -= x[sel].mean(0)
    cov = np.einsum('nl,nlc,nld->cd', w[inv], x, x)
    ratio = cov / cov.diagonal()[:, None].clip(1.e-14)
    linked = ((ratio*ratio.T > .93) & (ratio > 1.5) & (ratio < 2.5))
    return (linked & linear[:, None]).any(0) & ~linear


def head_mode(a, b, v, p, geo, *, exchange=True, simple=False, check=None):
    """Fit an anticorrelated scalar response to the norm of linear responses.

    The two-sided fit is conditional on a stable gap. Independent broad-side
    and narrow-side spaces make it possible to represent an interior jump.
    The narrow fit can admit a weak trace anchor when fewer than five
    sensors support its five basis coefficients.
    """
    lo, hi = geo['left'], geo['right']
    extent = geo['extent']
    front, back = a[:, 0] < lo, a[:, 0] > hi
    narrow = b[:, 0] > .5*(lo+hi)
    if front.sum() < 4 or back.sum() < 3:
        return None, dict(accepted=False, reason='sparse')
    energy = .5*np.sum(v*v, axis=2)
    site = np.where(front, energy, -np.inf).argmax(1)
    rows = np.arange(len(v))
    entry = p[rows, site]
    nfast = max(4, int(round(np.sqrt(len(a))+1)))
    if check is not None:
        reference_v, reference_p = check
        kinetic = .5*np.sum(reference_v**2, axis=1)
        top = np.argsort(-kinetic, kind='stable')[:nfast]
        x0 = kinetic[top]-kinetic[top].mean()
        y0 = reference_p[top]-reference_p[top].mean()
        concordance = -(x0@y0)/max(np.linalg.norm(x0)*np.linalg.norm(y0), 1.e-14)
        if concordance < .6:
            return None, dict(accepted=False, reason='weak_anticorrelation',
                              anticorrelation=float(concordance))
    ix = np.argsort(-energy, axis=1, kind='stable')[:, :nfast]
    h = np.take_along_axis(energy, ix, axis=1)
    t = np.take_along_axis(p, ix, axis=1)
    h, t = h-h.mean(1, keepdims=True), t-t.mean(1, keepdims=True)
    dot = -(t*h).sum(1)
    beta = dot/(h*h).sum(1).clip(1.e-14)
    strength = dot*dot/((h*h).sum(1)*(t*t).sum(1)).clip(1.e-14)
    recover = np.maximum(beta, 0.)*energy[rows, site]
    if not exchange:
        recover[:] = 0.
    def downstream(u):
        d = u[:, 0]-hi
        h = u[:, 1]**2
        return np.column_stack((np.ones(len(u)), d, h, d*d, d*h))
    X = downstream(a[back])
    H = X.T@X+np.diag([0., 1.e-5, 1.e-5, 1.e-5, 1.e-5])
    rhs = X.T@p[:, back].T
    # When the design is rank-deficient, share a weak trace constraint.
    if len(X) < X.shape[1]:
        H[0, 0] += .5
        rhs[0] += .5*(entry-1.25*recover)
    coef = np.linalg.solve(H, rhs)
    back_field = (downstream(b)@coef).T

    def upstream(u):
        x, y = u.T
        return np.column_stack((np.ones(len(u)), x, x*x, y*y))
    T = upstream(a[front])
    trend = upstream(b)@local_ridge(T, np.ones(len(T)), [0., .16, .32, .32])
    bg = p[:, front]@trend.T
    along = (lo-b[:, 0]).clip(0.)
    taper = (1.-np.square(b[:, 1]/extent)).clip(0., 1.)
    if simple:
        start = a[site, 0, None]
        shape = ((b[:, 0]-start)/(lo-start)).clip(0., 1.)**2
    else:
        shape = np.exp(-.5*(along/(extent/np.sqrt(5.)))**2)
    front_field = bg + taper*(entry[:, None]+recover[:, None]*shape-bg)
    info = dict(accepted=True, rear=int(back.sum()), front=int(front.sum()),
                mean_slope=float(beta.mean()), mean_r2=float(strength.mean()),
                rank=int(np.linalg.matrix_rank(X)))
    if check is not None:
        info['anticorrelation'] = float(concordance)
    return np.where(narrow, back_field, front_field), info


def spatial_fit(s, q, field, mu, laws, query, *, geometry=True, exchange=True,
                layer=True, modes=True, simple=False, shift=True, angular=True,
                order=True, parity=True, coverage=True, scale=1., higher=True):
    """Choose channel-specific function spaces through support and cloud evidence."""
    geo = gap_evidence(query) if geometry else None
    a, b = q*2.-1., query*2.-1.
    n, _, c = field.shape
    output = np.zeros((n, len(b), c))
    linear = laws['linear']
    inv = np.unique(s['q'].reshape(-1, 2), axis=0, return_inverse=True)[1]
    inv = inv.reshape(s['w'].shape)
    w = np.exp(-np.minimum((np.linalg.norm(q-.5, axis=1)/.35)**6, 25.))
    secondary = coupling(s, inv, w, linear)
    amp = laws['lift'] & (s['y'] >= 0).all(axis=(0, 1)) & order
    # Soft radial evidence comes from within-object slopes on exterior sites.
    # Its inclusion can be independently tested by removing the mode.
    radial = np.clip((laws['radial_r2']-.35)/.30, 0., 1.) if modes else np.zeros(c)
    base = core_continuation(q, query, field, amp, shift=shift, angular=angular,
                             fixed=not coverage, modes=higher)
    axis = 1-geo['axis'] if geo is not None else laws['axis']
    active = laws['active']
    fluid = active[:, linear].all(1) if linear.any() else np.ones(len(q), bool)
    odd = (laws['reflection'][axis] < -.25) & parity
    single_sign = (mu >= 0.).all(0) | (mu <= 0.).all(0)
    info = dict(gap=geo, first_order=linear.tolist(), quadratic=secondary.tolist(),
                odd=odd.tolist(), radial_weight=radial.tolist(), amplitude=amp.tolist(),
                geometric_support=int(fluid.sum()), coupling={}, lengths=[])
    if geo is not None:
        aa, bb = coordinates(q, geo), coordinates(query, geo)
        width = geo['right']-geo['left']
        pos = bb[:, 0]
        before = pos <= .5*(geo['left']+geo['right'])
        distance = np.maximum(geo['left']-pos, pos-geo['right']).clip(0.)
    for j in range(c):
        if radial[j] >= 1.:
            output[:, :, j] = base[:, :, j]
            info['lengths'].append(None)
            continue
        use = active[:, j].copy()
        if use.sum() < 4:
            use[:] = True
        src = a[use]
        distance_mat = cdist(src, src)
        spacing = float(np.median(np.partition(distance_mat, 1, axis=1)[:, 1]))
        # Parity-odd fields automatically have a node at the symmetry plane.
        # A nonnegative even envelope admits smoother modes than signed fields.
        length = (1. if odd[j] else (2.5 if single_sign[j] else 1.75))*spacing
        if not coverage:
            length = .4
        # Do not enlarge a signed-response bandwidth beyond the query
        # half-width solely because the panel has fewer measurements.
        limit = .65 if single_sign[j] else (np.max(np.abs(b)) if coverage else .65)
        length = scale*float(np.clip(length, .2, max(.2, limit)))
        info['lengths'].append(length)
        K = mirror_map(src, b, axis, odd[j], length)
        pred = field[:, use, j]@K.T
        if geo is not None and layer and linear[j]:
            # A smooth layer rather than a categorical wall mask accommodates
            # near-wall points and avoids using hidden mesh connectivity.
            broad = 3. if odd[j] else 1.
            wake = 2.5 if single_sign[j] else 1.
            if simple:
                broad = wake = np.sqrt(2.)
            pred *= np.tanh(np.where(before, broad, wake)*distance/width)
        if geo is not None and secondary[j] and linear.any():
            v = field[:, fluid][:, :, linear]
            candidate, diag = head_mode(aa[fluid], bb, v, field[:, fluid, j], geo,
                                        exchange=exchange, simple=simple,
                                        check=(mu[fluid][:, linear], mu[fluid, j]))
            info['coupling'][str(j)] = diag
            if candidate is not None:
                pred = candidate
        output[:, :, j] = radial[j]*base[:, :, j] + (1.-radial[j])*pred
    return output, info


def evaluate(s, z, *, memory=True, pool=True, **kwargs):
    checked(s, z)
    q, field, mu, laws, diagnostics = response_fit(s, z, memory, pool)
    pred, spatial = spatial_fit(s, q, field, mu, laws, z['q'][0].astype(float), **kwargs)
    if not np.isfinite(pred).all():
        raise FloatingPointError('invalid prediction')
    return pred, dict(diagnostics, **spatial)


def predict(s, z):
    """Predict all channels at all supplied target positions, without labels."""
    return evaluate(s, z)[0]
