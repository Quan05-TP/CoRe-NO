"""Reference-only extrapolation of driven fields on a normalized 2-D grid.

There is no system identifier, channel identity or learned external weight file.
The same routine accepts an arbitrary number of scalar responses. Its radial
and reflection assumptions are priors, not consequences of the data alone.
"""
from itertools import product

import numpy as np
from scipy.spatial.distance import cdist

from .continuation import optimize
from .kernel import system
from .hxldc_operator import spatial


def features(s, z, mode):
    """Preserve trace amplitude and add memory only if variation is identifiable."""
    n = len(s['x'])
    x = np.vstack([d['x'][:, :, 2:].astype(float) for d in (s, z)])
    m = x.shape[1]
    if m < 2 or not np.isfinite(x).all():
        raise ValueError("a complete finite drive history of length >= 2 is required")
    terminal = x[:, -1]
    end = np.where(terminal[:n].std(0) > 1e-5, terminal, x.mean(1))
    if mode == 'endpoint':
        extra = np.empty((len(x), 0))
    elif mode in ('lag', 'rawlag'):
        extra = x[:, -1] - x[:, -1-max(1, int(round(m/6)))]
    elif mode == 'band':
        # A normalized sine basis puts the same number of coefficients into
        # each trace independently of the sampling frequency.
        d = (np.arange(m)+.5)/m
        raw = np.cos(np.pi*d[:, None]*np.arange(1, min(m, 9)))
        filt = raw @ (raw[-1] - raw[-1-max(1, int(round(m/6)))])
        extra = np.einsum('i,nij->nj', 2.*filt/m, x)
    elif mode == 'memory':
        lag = np.arange(m-1, -1, -1)
        filt = np.exp(-lag/max(m/12, 1))
        extra = x[:, -1] - np.einsum('i,nij->nj', filt/filt.sum(), x)
    else:
        raise ValueError('unknown temporal basis')
    def normal(a):
        sd = a[:n].std(0)
        return (a - a[:n].mean(0)) / sd.clip(1e-8), sd
    e, se = normal(end)
    if extra.shape[1]:
        a, sd = normal(extra)
        corr = np.mean(a[:n]*e[:n], axis=0)
        valid = (sd > 1e-5) & ((np.abs(corr) < .999) | (mode == 'rawlag'))
        x = np.column_stack([e[:, se > 1e-5], a[:, valid]])
    else:
        x = e[:, se > 1e-5]
    return np.column_stack((np.ones(len(x)), x/np.sqrt(max(1, x.shape[1]))))


def sites(s, z, temporal):
    """Whole-object PRESS for the response at each shared reference coordinate."""
    if (set(z) != {'q', 'x', 'xm', 'w', 'sx', 'sy'} or
            z['sy'].size or z['sx'].size or not np.all(z['q'] == z['q'][0])):
        raise ValueError('expected a shared query grid with zero target sensors')
    if not all(d['xm'].all() for d in (s, z)) or not np.all(s['w'] > 0):
        raise ValueError('expected complete traces and compacted reference sites')
    n, m, c = s['y'].shape
    if m < 4 or not len(z['q']) or not np.isfinite(s['y']).all():
        raise ValueError('at least four sites, finite responses and one target required')
    d = features(s, z, temporal)
    q, inv = np.unique(s['q'].reshape(-1, 2), axis=0, return_inverse=True)
    inv = inv.reshape(n, m)
    bank, fit = [], {}
    for j in range(len(q)):
        rows, cols = np.nonzero(inv == j)
        if len(rows) < 4 or len(set(rows)) != len(rows):
            raise ValueError('expected at least four independent objects at each site')
        key = tuple(rows)
        if key not in fit:
            g = (d @ d[rows].T)**2
            press, pr = system(g[rows], g, .01)
            pr[rows] = press
            fit[key] = pr
        y = s['y'][rows, cols].astype(float)
        mean = np.broadcast_to(y.mean(0), (len(d), c)).copy()
        mean[rows] = (y.sum(0)-y)/(len(rows)-1)
        bank.append(np.stack([mean, fit[key] @ y]))
    return q.astype(float), inv, np.stack(bank, axis=2), d.shape[1]-1


def support_laws(s, q, inv, mu):
    """Separate evidence for drive homogeneity, radial order and parity.

    A power relation between responses does not imply a zero at the center.
    Require a separately measured radial trend before trying a radial lift.
    """
    y = s["y"].astype(float)
    radius = np.linalg.norm(q-.5, axis=1)
    w = np.exp(-np.minimum((radius/.35)**6, 25.))
    floor = np.abs(y).max((0, 1)).clip(1.e-12)*1.e-10
    logy = np.log(np.maximum(np.abs(y), floor))
    active = np.empty_like(mu, bool)
    for j in range(len(q)):
        use = inv == j
        logy[use] -= logy[use].mean(0)
        active[j] = (np.abs(y[use]) > floor).any(0)
    cov = np.einsum('nl,nlc,nld->cd', w[inv], logy, logy)
    ratio = cov / cov.diagonal()[:, None].clip(1.e-14)
    linear = ((ratio*ratio.T > .93) & (ratio > 1.5) & (ratio < 2.5)).any(1)
    # Within-object slopes do not mistake a different set of observed drivers
    # at each site for a spatial trend on complementary reference panels.
    weight = w[inv][:, :, None] * (np.abs(y) > floor)
    weight /= weight.sum(1, keepdims=True).clip(1.e-14)
    u = np.log(radius[inv][:, :, None].clip(1.e-12))
    v = np.log(np.maximum(np.abs(y), floor))
    x = u - (weight*u).sum(1, keepdims=True)
    h = v - (weight*v).sum(1, keepdims=True)
    xx = (weight*x*x).sum((0, 1))
    hh = (weight*h*h).sum((0, 1))
    hx = (weight*x*h).sum((0, 1))
    slope = hx / xx.clip(1.e-12)
    r2 = hx**2 / (xx*hh).clip(1.e-14)
    lifting = linear & (slope > .5) & (slope < 1.5) & (r2 > .45)
    # Inner weighted reflection concordance, using only pairs on opposite sides.
    score = []
    a = 2.*q-1.
    for j in (0, 1):
        mirrored = a.copy()
        mirrored[:, j] *= -1
        weights = np.exp(-cdist(a, mirrored, 'sqeuclidean')/(2*.2**2))
        weights *= a[:, None, j]*a[None, :, j] < 0.
        weights *= np.exp(-(radius[:, None]/.425)**4)
        z = mu / np.sqrt(np.mean(mu**2, axis=0)).clip(1.e-15)
        num = 2.*(z*(weights@z)).sum(0)
        den = np.sum(weights[:, :, None]*(z[:, None]**2+z[None, :]**2), axis=(0, 1))
        score.append(num/den.clip(1.e-12))
    score = np.stack(score)
    axis = int(np.argmax(np.abs(score).mean(1)))
    sign = np.where(score[axis] < -.25, -1., 1.)
    return dict(active=active, linear=linear, lift=lifting, axis=axis, sign=sign,
                slope=slope, radial_r2=r2, reflection=score)


def reflected(a, b, axis, sign, annulus=True, high=False):
    """Positive-definite even/odd kernels with fixed feature parity."""
    v = a.copy()
    v[:, axis] *= -1.
    scale = np.asarray(list(product((.21, .30, .4, .50, .65),
                                    (.24, .34, .44), (.03, .12))))
    if axis == 0:
        scale = scale[:, [1, 0, 2]]
    if high:
        scale[:, :2] *= .5
    def kernel(p):
        d = p[None, :, None, :]/scale[:, None, None, :2]
        def k(r):
            return np.exp(-.5*((d - r[None, None]/scale[:, None, None, :2])**2).sum(-1))
        return k(a) + sign*k(v)
    g = kernel(a) + np.eye(len(a))*scale[:, 2, None, None]
    inverse = np.linalg.solve(g, np.broadcast_to(np.eye(len(a)), g.shape))
    # For PRESS, omit the diagonal then normalize by the deleted leverage.
    B = -inverse / np.diagonal(inverse, axis1=1, axis2=2)[:, :, None]
    B[:, np.arange(len(a)), np.arange(len(a))] = 0.
    A = kernel(b)@inverse
    if sign == 1:
        A += (1.-A.sum(2, keepdims=True))/len(a)
        B += ((1.-B.sum(2, keepdims=True))/(len(a)-1))*(1.-np.eye(len(a)))
    if annulus:
        # When querying a hole, near-center leave-one-site errors still
        # benefit from other same-radius probes that disappear at deployment.
        # Replace each innermost validation row by an outward-only kernel.
        ids = np.argsort((a*a).sum(1))
        for frac in (.3, .2, .1):
            cut = max(1, round(frac*len(a)))
            keep, hide = ids[cut:], ids[:cut]
            sub = g[:, keep][:, :, keep]
            interp = np.linalg.solve(sub, g[:, keep][:, :, hide]).transpose(0, 2, 1)
            if sign == 1:
                interp += (1.-interp.sum(2, keepdims=True))/len(keep)
            B[:, hide] = 0.
            B[:, hide[:, None], keep] = interp
    return B, A


def trends(a, b, axis, high=False):
    """Low-frequency trends with sensitivity to unsupported curvature controlled by ridge."""
    if axis == 0:
        a = a[:, ::-1]
        b = b[:, ::-1]
    def design(p):
        x, y = p.T
        phi = [np.ones(len(p)), x, x*x, y*y]
        if high:
            phi.extend([np.sin(2.*np.pi*x), np.cos(2.*np.pi*x), np.cos(2.*np.pi*y)])
        return np.column_stack(phi)
    X, Q = design(a), design(b)
    smooth = np.stack([np.linalg.solve(X.T@X+np.diag([0., r, k, k]+([k]*3 if high else [])), X.T)
                       for r, k in product((1., 4., 16., 64., 256.), (1., 2., 4., 8., 16., 32.))])
    B = X@smooth
    i = np.arange(len(a))
    leverage = B[:, i, i]
    B[:, i, i] = 0.
    B /= (1.-leverage[:, :, None]).clip(1.e-10)
    return B, Q@smooth


def banks(q, r, laws, geometry):
    """Choose the function space from the observed response, not a system label."""
    if geometry not in ('off', 'auto', 'point', 'reflect', 'high', 'unsigned'):
        raise ValueError('unsupported geometry mode')
    bank = {}
    choices = []
    c = laws['active'].shape[1]
    for j in range(c):
        radial = laws['radial_r2'][j] > .45
        linear = bool(laws['linear'][j])
        sign, axis = laws['sign'][j], laws['axis']
        if geometry == 'unsigned':
            sign = 1.
        active = laws['active'][:, j].copy()
        if active.sum() < 4 or geometry == 'off':
            active[:] = True
        if geometry == 'off' or radial:
            family = 'stretch'
        elif linear or geometry == 'reflect':
            family = 'parity'
        else:
            family = 'trend'
        key = (family, sign if family == 'parity' else 0., tuple(active))
        if key not in bank:
            a = q[active]
            if family == 'stretch':
                # Scaling the coordinates of boundary charts would shift the
                # assumed unit domain. Change only raw spatial kernel lengths.
                if geometry == 'high':
                    B, A = short_scale(a, r)
                else:
                    B, A = spatial(a, r, 0, False, False)
            elif family == 'parity':
                B, A = reflected(2.*a-1., 2.*r-1., axis, sign,
                                 annulus=geometry != 'point', high=geometry == 'high')
            else:
                B, A = trends(2.*a-1., 2.*r-1., axis, high=geometry == 'high')
            bank[key] = (B, A)
        choices.append((family, active, bank[key]))
    return choices


def short_scale(q, r):
    from .hxldc_operator import charts
    from .continuation import kriging, space_bank
    cal, query = [], []
    for src, dst in zip(charts(q, False), charts(r, False)):
        for _, family, length, ridge in space_bank()[:3]:
            spec = ('raw', family, length*.5, ridge)
            cal.append(kriging(src, src, np.eye(len(q)), spec, omit=True)[0])
            query.append(kriging(src, dst, np.eye(len(q)), spec)[0])
    return np.stack(cal), np.stack(query)


def evaluate(s, z, temporal='lag', geometry='auto', order='joint', inner=True):
    """Return fields and fit diagnostics. No target labels are read."""
    q, inv, bank, rank = sites(s, z, temporal)
    n = len(s['x'])
    r = z['q'][0].astype(float)
    y = s['y'].astype(float)
    scale = y.std((0, 1)).clip(1.e-7)
    laws = support_laws(s, q, inv, bank[0, n])
    if order == 'joint':
        power = laws['lift']
    elif order == 'off':
        power = np.zeros_like(laws['lift'])
    elif order == 'amplitude':
        power = laws['linear']
    elif order == 'radial':
        power = ((laws['slope'] > .5) & (laws['slope'] < 1.5) &
                 (laws['radial_r2'] > .45))
    else:
        raise ValueError(order)
    choices = banks(q, r, laws, geometry)
    co = np.linalg.norm(q-.5, axis=1)/.25
    target = np.linalg.norm(r-.5, axis=1)/.25
    x, u = co[:, None]**power, target[:, None]**power
    if np.min(x) < 1.e-8:
        raise ValueError('invalid radial basis at support')
    bank /= x
    train = np.zeros((2, 30)+y.shape)
    for j, (_, active, (B, _)) in enumerate(choices):
        ids = np.flatnonzero(active)
        obs = active[inv]
        loc = np.cumsum(active)-1
        v = bank[:, :n, :, j][:, :, ids]
        pred = np.einsum('frs,dns->dfnr', B, v, optimize=True)
        i, k = np.nonzero(obs)
        train[:, :, i, k, j] = pred[:, :, i, loc[inv[i, k]]] * x[inv[i, k], j]
    w = s['w']
    if inner:
        w = w * np.exp(-np.minimum((co[inv]*.25/.32)**6, 25.))
        w = w / w.sum(1, keepdims=True)
    train = train.reshape((-1,)+y.shape)
    coef = optimize((train/scale)[:, None], None, y/scale, w, 'stack', 320)
    coef = coef.reshape(2, 30, -1)
    output = np.zeros((len(z['x']), len(r), y.shape[-1]))
    for j, (_, active, (_, A)) in enumerate(choices):
        matrix = np.einsum('df,frs->drs', coef[:, :, j], A)
        v = bank[:, n:, :, j][:, :, np.flatnonzero(active)]
        output[:, :, j] = np.einsum('drs,dns->nr', matrix, v, optimize=True) * u[:, j]
    info = {k: np.asarray(v).tolist() for k, v in laws.items() if k != 'active'}
    info.update(power=power.tolist(), families=[family for family, _, _ in choices],
                driver_features=int(rank), driver_weight=coef[1].sum(0).tolist())
    return output, info


def predict(s, z):
    """Single public prediction API for every response channel and system."""
    return evaluate(s, z)[0]
