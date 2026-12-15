"""Frozen-background updates from low-rank external response innovations.

The only response channels are the fixed wall taps (airfoils) or the solid
temperature readings (CH). All nuisance fits use the source training view.
"""
import numpy as np
import torch
from torch import nn
from .model import _lift


def _folds(groups, drivers):
    """Assign whole source groups. Keep duplicate driver programs together."""
    _, labels = np.unique(groups, return_inverse=True)
    labels = labels.reshape(-1)
    parent = np.arange(labels.max()+1)

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    seen = {}
    for i, d in zip(labels, drivers):
        old = seen.setdefault(d.tobytes(), i)
        parent[root(i)] = root(old)
    components, ids = np.unique([root(i) for i in labels], return_inverse=True)
    count = min(5, len(components))
    if count < 2:
        raise ValueError('need independent training groups with different drivers')
    return np.random.default_rng(749).permutation(len(components))[ids] % count


def _forecast(drivers, response, groups):
    """Cross-fit ridge with an unpenalized intercept in the smaller system.

    Global normalization of driver features uses no response. The predictors
    and held-out forecasts are fitted separately for each target fold.
    """
    mean = drivers.mean(0)
    sd = drivers.std(0)
    active = sd > 1.e-6
    sd = np.where(active, sd, 1.)
    z = (drivers-mean)/sd
    z = np.concatenate([z, .25*z**2], axis=1)
    folds = _folds(groups, drivers)
    slopes, offsets = [], []
    held = np.zeros_like(response)
    penalty = .03*max(1, active.sum())
    for fold in np.unique(folds):
        keep = folds != fold
        x, y = z[keep], response[keep]
        u, v = x.mean(0), y.mean(0)
        x, y = x-u, y-v
        if len(x) < x.shape[1]:
            gram = x@x.T + penalty*np.eye(len(x))
            w = x.T@np.linalg.solve(gram, y)
        else:
            gram = x.T@x + penalty*np.eye(x.shape[1])
            w = np.linalg.solve(gram, x.T@y)
        b = v-u@w
        held[~keep] = z[~keep]@w+b
        slopes.append(w)
        offsets.append(b)
    # A fixed projection indexes training rows without relying on bitwise
    # equality. It has no role at inference, even for identical programs.
    sketch = np.random.default_rng(419).normal(size=(len(mean), 24))/np.sqrt(len(mean))
    keys = ((drivers-mean)/sd)@sketch
    return (mean, sd, np.mean(slopes, axis=0), np.mean(offsets, axis=0),
            sketch, keys, held), folds


def _modes(residual, cap):
    """Project standardized OOF errors onto stable empirical sensor modes."""
    rms = np.sqrt(np.mean(residual**2, axis=0)).clip(min=1.e-6)
    r = residual/rms
    s, v = np.linalg.eigh(r.T@r/len(r))
    ids = np.argsort(-s)[:cap]
    s, v = s[ids].clip(min=0), v[:, ids]
    v *= np.sign(v[np.abs(v).argmax(axis=0), np.arange(len(s))])
    # Suppress directions whose empirical signal power vanishes. The
    # measurement-space projection makes no claim about interior observability.
    return rms, v, np.sqrt(s)/(s+.1)


class Correction(nn.Module):
    """A field increment linear in projected innovations for fixed drivers.

    Source fitting requires batches of unaugmented training observations.
    At evaluation the expected reading is the mean of the fold estimators.
    """
    def __init__(self, train, anchor, width=64):
        super().__init__()
        if train.name != 'train' or train.task not in ('CH', 'AR', 'AA', 'AG'):
            raise ValueError('expected an external-response training task')
        if anchor.response or anchor.response_index != train.din-1:
            raise ValueError('anchor must have been trained without response payloads')
        if anchor.dout != train.dout or anchor.token_shape != train.x.shape[1:]:
            raise ValueError('incompatible background')
        self.anchor = anchor.requires_grad_(False).eval()
        for p in anchor.parameters():
            p.grad = None
        self.shifted = False
        self.dout = train.dout
        x = np.asarray(train.observations(slice(None)), dtype=np.float64)
        if train.task == 'CH':
            ids = np.arange(x.shape[1])
        else:
            layout = x[..., 7] > .5
            if not ((layout == layout[:1]).all() and layout[0].sum() == 16):
                raise ValueError('expected fixed 16-tap layout')
            ids = np.flatnonzero(layout[0])
        if len(ids) % 8:
            raise ValueError('expected ordered banks of eight sensors')
        self.register_buffer('ids', torch.tensor(ids, dtype=torch.long))
        d = x[..., :-1].reshape(len(x), -1)
        y = x[:, ids, -1]
        if not (np.isfinite(d).all() and np.isfinite(y).all()):
            raise ValueError('nonfinite training data')
        fit, folds = _forecast(d, y, train.groups)
        self.register_buffer('folds', torch.tensor(folds, dtype=torch.long))
        fields = ('mean', 'spread', 'slope', 'intercept', 'projection', 'keys', 'held')
        for name, value in zip(fields, fit):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))
        # Fail closed if compression aliases a source to the wrong forecast.
        for i in range(0, len(x), 64):
            rows = torch.tensor(x[i:i+64], dtype=torch.float32)
            if not torch.equal(self.expected(rows), self.held[i:i+64]):
                raise ValueError('ambiguous training driver in fold lookup')
        rms, v, gain = _modes(y-fit[-1], min(16, max(1, width//4)))
        for name, value in [('rms', rms), ('modes', v), ('gain', gain)]:
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))
        self.context = nn.Sequential(nn.LayerNorm(anchor.width), nn.Linear(anchor.width, width))
        self.geometry = nn.Linear(13+len(gain), width)
        self.basis = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                   nn.Linear(width, train.dout*len(gain)))
        self.rank = len(gain)

    def train(self, mode=True):
        super().train(mode)
        self.anchor.eval()
        return self

    @torch.no_grad()
    def expected(self, x):
        """Predict standardized readings using only exogenous features."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = (x[..., :-1].flatten(1).float()-self.mean)/self.spread
            if self.training:
                # The nearest training program is used solely to choose an
                # OOF forecast, avoiding numerical exact-match checks.
                key = z@self.projection
                ix = (key[:, None]-self.keys).square().sum(-1).argmin(1)
                return self.held.index_select(0, ix)
            return torch.cat([z, .25*z.square()], dim=1)@self.slope+self.intercept

    def innovations(self, x):
        z = (x.index_select(1, self.ids)[..., -1]-self.expected(x))/self.rms
        if self.shifted:
            # Preserve sides and time, moving each residual by four strips.
            z = z.reshape(len(x), -1, 8).roll(4, 2).flatten(1)
        return (z@self.modes)*self.gain

    def parts(self, x, q):
        with torch.no_grad():
            prior = self.anchor(x, q)
            h = self.anchor.features(x)
        c = self.innovations(x)
        xy = x.index_select(1, self.ids)[..., :2]
        d2 = (q.unsqueeze(2)-xy.unsqueeze(1)).square().sum(-1)
        w = (d2+.01).reciprocal()
        local = (w/w.sum(-1, keepdim=True))@self.modes
        field = self.geometry(torch.cat([_lift(q), local], -1)) + self.context(h)[:, None]
        basis = self.basis(field).unflatten(-1, (self.dout, self.rank))
        delta = (basis*c[:, None, None, :]).sum(-1)/self.rank**.5
        return prior, delta

    def forward(self, x, q, ctx=None):
        base, delta = self.parts(x, q)
        return base+delta
