"""Predict spatial coefficients from sparse source probes with an IDW fallback.

For each channel, spatial leave-block-out errors guide a trend correction to
inverse distance weighting (IDW). Physical mean and inter-case fluctuations
can have different symmetries. This construction leaves the values provided
by the upstream predictor at every probe intact. No query labels are used.
"""
import numpy as np
import torch
from torch import nn


# Every candidate acts linearly on the retained physical readings. A missing
# intercept imposes zero at the origin in physical units, not standardized ones.
_TERMS = {
    'affine': ('one', 'x', 'y'),
    'radial': ('one', 'r'),
    'radial2': ('one', 'r2'),
    'origin': ('r',),
    'origin2': ('r2',),
    'constant': ('one',),
    'even_xy': ('one', 'x2', 'y2'),
    'quadratic': ('one', 'x', 'y', 'x2', 'xy', 'y2'),
}
for axis in ('x', 'y'):
    _TERMS[axis] = ('one', axis)
    _TERMS[axis+'2'] = ('one', axis, axis+'2')
    _TERMS[axis+'3'] = ('one', axis, axis+'2', axis+'3')
    _TERMS['even_'+axis] = ('one', axis+'2')
    _TERMS['odd_'+axis] = (axis, axis+'3')
    _TERMS['offset_odd_'+axis] = ('one', axis, axis+'3')
    _TERMS['origin_'+axis] = (axis,)
_NAMES = tuple(_TERMS)


def _terms(q):
    x, y = q[..., 0]-.5, q[..., 1]-.5
    r2 = x*x + y*y
    r = np.sqrt(r2) if isinstance(q, np.ndarray) else torch.sqrt(r2)
    return dict(one=r*0+1, x=x, y=y, xy=x*y, r=r, r2=r2,
                x2=x*x, y2=y*y, x3=x**3, y3=y**3)


def _spacing(a):
    distances = ((a[:, None]-a)**2).sum(-1)
    np.fill_diagonal(distances, np.inf)
    return float(np.sqrt(np.median(distances.min(1))))


def _projection(a, name):
    terms = _terms(a)
    f = np.stack([terms[k] for k in _TERMS[name]], axis=-1)
    w = np.ones(len(a))
    if name in ('radial', 'radial2', 'origin', 'origin2'):
        # Local radial fitting around the innermost ring. Fall back to
        # a regularized solve when the source rings have little separation.
        w = np.exp((terms['r2'].min()-terms['r2'])/.2**2)
        if name in ('origin', 'origin2'):
            # Average the response per unit radius (or radius squared).
            w /= np.maximum(f[:, 0]**2, 1.e-6)
    w /= w.sum()
    h = f.T*w
    p = np.linalg.solve(h@f + 1.e-9*np.eye(len(h)), h)
    return p, np.eye(len(a))-f@p


def _folds(a):
    # Compare interior slabs and a central hole by open width, measured
    # solely from the design. Never use the test-query distribution.
    d = np.abs(a-.5)
    gaps = np.column_stack((d, np.linalg.norm(d, axis=1)))
    axis = np.argmax(np.r_[d.min(0), gaps[:, 2].min()/np.sqrt(2)])
    dist = gaps[:, axis]
    # Whole ties at a particular distance always stay together.
    order = np.sort(dist)
    masks = []
    for fraction in (.08, .16, .25, .36):
        threshold = order[max(0, int(round(len(a)*fraction))-1)]
        omit = dist <= threshold + 1.e-7
        if (~omit).sum() >= 6 and (not masks or not np.array_equal(omit, masks[-1])):
            masks.append(omit)
    return ('x', 'y', 'r')[axis], masks


def _fold_predictions(a, q):
    d2 = ((q[:, None]-a)**2).sum(-1)
    w = 1./(d2+1.e-14)
    w /= w.sum(1, keepdims=True)
    taper = np.exp(-4*d2.min(1, keepdims=True)/_spacing(a)**2)
    bank = []
    terms = _terms(q)
    for name in _NAMES:
        p, residual = _projection(a, name)
        f = np.stack([terms[k] for k in _TERMS[name]], -1)
        bank.append(f@p + taper*(w@residual))
    return w, np.stack(bank)


def _select(a, mean, cov):
    """Minimize worst blocked loss ratio over candidate and gate.

    Each covariance C encodes the exact average squared fluctuation error
    h C h' of a linear contrast h. The same formula, using the rank-one
    uncentered mean matrix, evaluates the mean map in physical units.
    """
    axis, folds = _folds(a)
    mats = np.stack((np.einsum('ic,jc->cij', mean, mean), cov))
    levels = np.linspace(0., 1., 9)
    ratios = []
    for omit in folds:
        w, alternatives = _fold_predictions(a[~omit], a[omit])
        base = -np.eye(len(a))[omit]
        base[:, ~omit] = w
        delta = np.zeros((len(alternatives), *base.shape))
        delta[:, :, ~omit] = alternatives - w
        # Error of base + alpha * delta, evaluated without constructing
        # candidate x case x probe tensors.
        eb = np.einsum('mi,tcij,mj->tc', base, mats, base, optimize=True)
        cross = np.einsum('mi,tcij,kmj->tck', base, mats, delta, optimize=True)
        var = np.einsum('kmi,tcij,kmj->tck', delta, mats, delta, optimize=True)
        floor = np.trace(mats, axis1=-2, axis2=-1)*1.e-11 + 1.e-18
        inc = 2*cross[..., None]*levels + var[..., None]*levels**2
        ratios.append(1 + inc/np.maximum(eb, floor)[..., None, None])
    # Reject extrapolators with large amplification of independent probe
    # noise inside the inferred gap. This uses only a fixed synthetic mesh.
    grid = np.linspace(0., 1., 17)
    probe = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    if axis == 'r':
        distance = lambda t: np.linalg.norm(t-.5, axis=1)
    else:
        distance = lambda t: np.abs(t[:, 'xy'.index(axis)]-.5)
    probe = probe[distance(probe) <= distance(a).min()+1.e-8]
    base, alternatives = _fold_predictions(a, probe)
    gain = np.linalg.norm(base + levels[None, :, None, None] *
                          (alternatives[:, None]-base), axis=-1).max(axis=-1)
    chosen = []
    gates = []
    loss = []
    risk = np.maximum(0., np.max(ratios, axis=0)) if ratios else None
    for part in range(2):
        names, weights, risks = [], [], []
        for ch in range(mean.shape[1]):
            name, gate, value = 'idw', 0., 1.
            if risk is not None and len(folds) >= 2:
                table = np.where(gain <= 2., risk[part, ch], np.inf)
                i, j = np.unravel_index(table.argmin(), table.shape)
                # Prefer an unmixed extension if fitting a second coefficient
                # saves less than one percent of the IDW reference error.
                pure = table[:, -1].argmin()
                if table[pure, -1] <= table[i, j] + .01:
                    i, j = pure, len(levels)-1
                if table[i, j] < .95:
                    name, gate, value = _NAMES[i], float(levels[j]), float(table[i, j])
            names.append(name)
            weights.append(gate)
            risks.append(value)
        chosen.append(names)
        gates.append(weights)
        loss.append(risks)
    return dict(choices=chosen, gates=gates, worst_ratio=loss, direction=axis,
                holdouts=[int(m.sum()) for m in folds])


class Extension(nn.Module):
    """Fixed-coordinate source fit. Apply using at(q, standardized_values)."""

    def __init__(self, train, device):
        super().__init__()
        if train.name != 'train':
            raise ValueError('source train view required')
        a = np.asarray(train.q, dtype=np.float64)
        if (a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or
                len(np.unique(a, axis=0)) != len(a) or not np.isfinite(a).all() or
                getattr(train, 'mask', None) is not None):
            raise ValueError('fixed, distinct training probes required')
        y = np.asarray(train.y, dtype=np.float64)
        mu = np.asarray(train.ym, dtype=np.float64)
        sd = np.asarray(train.ys, dtype=np.float64)
        if y.ndim != 3 or y.shape[1:] != (len(a), len(mu)) or not (sd > 0).all():
            raise ValueError('incompatible source labels or scales')
        mean = y.mean(0)
        residual = y-mean
        cov = np.einsum('nic,njc->cij', residual, residual, optimize=True)/len(y)
        self.diagnostics = _select(a, mean, cov)
        self.choices, self.gates = self.diagnostics['choices'], self.diagnostics['gates']
        def save(name, x):
            self.register_buffer(name, torch.tensor(x, device=device, dtype=torch.float64))
        save('anchors', a)
        save('mean', mean/sd)
        save('offset', mu/sd)
        self.spacing2 = _spacing(a)**2
        for name in sorted(set(sum(self.choices, [])) - {'idw'}):
            p, residual = _projection(a, name)
            save('project_'+name, p)
            save('residual_'+name, residual)

    def at(self, q, values):
        if q.ndim == 2:
            q = q.unsqueeze(0).expand(len(values), -1, -1)
        if (q.ndim != 3 or q.shape[0] != len(values) or q.shape[2] != 2 or
                values.ndim != 3 or values.shape[1:] != self.mean.shape):
            raise ValueError('need [B,Q,2] coordinates and [B,probes,channels] predictions')
        q = q.double()
        terms = _terms(q)
        distances = (q.unsqueeze(-2)-self.anchors).square().sum(-1)
        w = (distances + 1.e-14).reciprocal()
        w = w/w.sum(-1, keepdim=True)
        nearest, idx = distances.min(-1, keepdim=True)
        taper = (-4*nearest/self.spacing2).exp()
        # Working in physical units divided by train standard deviations.
        # Subtract the physical output offset only after composing both parts.
        anomaly = values.double()+self.offset-self.mean
        output = w @ values.double()
        for part, probes in enumerate((self.mean.expand_as(values), anomaly)):
            for ch, name in enumerate(self.choices[part]):
                if name == 'idw':
                    continue
                v = probes[..., ch]
                f = torch.stack([terms[t] for t in _TERMS[name]], dim=-1)
                beta = v @ getattr(self, 'project_'+name).T
                local = v @ getattr(self, 'residual_'+name).T
                trend = (f*beta[:, None]).sum(-1)
                correction = (w * (taper*local[:, None]-v[:, None])).sum(-1)
                output[..., ch] += self.gates[part][ch]*(trend+correction)
        # Exact cardinality, including arbitrary predictions at the probes.
        direct = values.gather(1, idx.expand(-1, -1, values.size(2)))
        return torch.where(nearest == 0., direct, output.to(values.dtype))

    forward = at
