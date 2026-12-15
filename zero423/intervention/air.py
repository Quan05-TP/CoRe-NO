"""Pressure + transported eddy viscosity on the sparse AirfRANS views.

Output channels 0:3 are placeholders. The caller must replace their scores
with those of the same frozen pressure-panel solution for both methods.
The fourth channel is fitted only on source probes outside the core.
The matched and level-only fits use identical minibatches and operations.
Different airfoils are observational contrasts, never interventions.
"""
import math
import numpy as np
import torch
from torch import nn


# Distances in chord lengths in the original fixed airfoil frame.
SHAPE_LIMIT = .015
POINT_LIMIT = .020


def _geometry_ids(tr):
    """For coverage reporting only. No nominal geometry enters the model."""
    keys = []
    for name in map(str, tr.groups):
        parts = name.split('_')
        if tr.task == 'AG' and name.startswith(('4/', '5/')):
            key = name
        elif len(parts) in (7, 8) and parts[:2] == ['airFoil2D', 'SST']:
            key = '/'.join([str(len(parts)-3)]+[repr(float(v)) for v in parts[4:]])
        else:
            return None
        keys.append(key)
    return np.asarray(keys)


def _same_shape_distances(x):
    # One measured curve per side. Canonicalize side order before matching.
    xy = x[..., :2].astype(np.float64).reshape(len(x), 2, -1, 2) * [8., 4.]
    flip = xy[:, 0, :, 1].mean(1) < xy[:, 1, :, 1].mean(1)
    xy[flip] = xy[flip, ::-1]
    xy -= xy[:, :, -1].mean(1)[:, None, None]
    row = xy.reshape(len(x), -1)
    g = row @ row.T / x.shape[1]
    d = np.diag(g)
    return np.sqrt(np.maximum(0., d[:, None]+d[None]-2*g))


def _match(tr):
    if (tr.name != 'train' or tr.task not in ('AR', 'AA', 'AG')
            or tr.n < 2 or tr.x.shape != (tr.n, 240, 9)
            or tr.q.ndim != 3 or tr.q.shape[0] != tr.n or tr.mask is not None):
        raise ValueError('requires sparse AirfRANS training cases')
    if getattr(tr, 'core', None) is not None and tr.core.any():
        raise ValueError('training includes forbidden interior labels')
    d = _same_shape_distances(tr.x)
    uv = np.asarray(tr.x[:, 0, 3:5], dtype=np.float64)
    speed = np.linalg.norm(uv, axis=1)
    theta = np.degrees(np.arctan2(uv[:, 1], uv[:, 0]))
    ds = np.abs(speed[:, None]-speed[None, :])
    da = np.abs(theta[:, None]-theta[None, :])
    changed = (ds >= 4.) | (da >= 1.5)
    # Prioritize nearly identical contours. Allow all cases as anchors;
    # without a suitable partner the additional loss is exactly zero.
    ranks = d + (~changed).astype(float)*10.
    np.fill_diagonal(ranks, np.inf)
    candidates = ranks.argsort(1, kind='stable')[:, :min(4, tr.n-1)]
    a = np.arange(tr.n)[:, None]
    eligible = changed[a, candidates] & (d[a, candidates] <= SHAPE_LIMIT)
    # Prefer measured identical contours if any are available for an anchor.
    identical = eligible & (d[a, candidates] <= 1.e-6)
    eligible = np.where(identical.any(axis=1, keepdims=True), identical, eligible)
    keep = eligible.sum(1).clip(min=1)
    a = np.repeat(np.arange(tr.n), keep)
    b = candidates[np.arange(len(candidates))[:, None], np.arange(candidates.shape[1])]
    b = b[np.arange(candidates.shape[1])[None] < keep[:, None]]
    # Probe index refers to the same original lattice request; the converter
    # snaps each request to a different mesh. Reject large displacements.
    offsets = (tr.q[a]-tr.q[b])*[8., 4.]
    gap = np.sqrt((offsets**2).sum(-1))
    geom = d[a, b, None]
    used = (geom <= SHAPE_LIMIT) & changed[a, b, None] & (gap <= POINT_LIMIT)
    confidence = used * np.exp(-.5*((geom/.009)**2+(gap/.012)**2))
    ids = _geometry_ids(tr)
    pairs_equal = None
    exact = None
    if ids is not None:
        same = ids[:, None] == ids[None]
        pairs_equal = int(np.triu(same & changed, 1).sum())
        exact = int((used & same[a, b, None] & (gap <= 1.e-6)).sum())
    info = dict(
        kind='observational_near_shape', cases=tr.n,
        source_points_per_case=int(tr.q.shape[1]),
        candidate_edges_directed=len(a),
        eligible_edges_directed=int(used.any(1).sum()),
        anchors_with_contrast=int(len(np.unique(a[used.any(1)]))),
        equal_nominal_geometry_pairs_unordered=pairs_equal,
        aligned_nominal_equal_directed_points=exact,
        contrast_points_directed=int(used.sum()),
        mean_confidence=float(confidence.mean()),
        mean_shape_rms=float(geom[used.any(1)].mean()) if used.any() else None,
        mean_probe_distance=float(gap[used].mean()) if used.any() else None,
        max_shape_rms=SHAPE_LIMIT, max_probe_distance=POINT_LIMIT,
        min_speed_or_angle_change=[4., 1.5],
        interpretation='approximate differences, not randomized interventions')
    return keep, b, confidence.astype('f'), info


def _features(x, q, xm, xs, typical):
    """Map wall taps and queries into a gust- and circulation-aligned frame."""
    flow = x[:, 0, 3:5]*xs[3:5] + xm[3:5]
    speed = flow.norm(dim=1, keepdim=True).clamp_min(1.)
    ratio = (speed/typical).clamp(.3, 3.)
    sides = x.reshape(len(x), 2, 120, 9)
    taps = sides[:, :, 7::15]
    mask = taps[..., 7]
    pressure = (taps[..., 8]*xs[8]+xm[8])*mask
    # Remove the arbitrary pressure gauge. Standard views have all 16 taps.
    mean_p = pressure.sum((1, 2), keepdim=True)/mask.sum((1, 2), keepdim=True).clamp_min(1.)
    cp = ((pressure-mean_p)*mask * (2./speed.square())[:, :, None]).clamp(-6., 6.)
    tail = sides[:, :, -1, :2].mean(1)
    height = 4.*(taps[..., 1]-tail[:, None, 1:2])
    top = height[:, 0].mean(1, True) >= height[:, 1].mean(1, True)
    upper_p = torch.where(top, cp[:, 0], cp[:, 1])
    lower_p = torch.where(top, cp[:, 1], cp[:, 0])
    upper_h = torch.where(top, height[:, 0], height[:, 1])
    lower_h = torch.where(top, height[:, 1], height[:, 0])
    slope = (flow[:, 1:2]/flow[:, :1].clamp_min(1.)).clamp(-.5, .5)
    lift = (lower_p-upper_p).mean(1, True)
    # Learn both signs of lift in a common vertical orientation.
    mirror = lift + .25*slope < 0
    sign = 1.-2.*mirror.to(x.dtype)
    cp1 = torch.where(mirror, lower_p, upper_p)
    cp2 = torch.where(mirror, upper_p, lower_p)
    h1 = torch.where(mirror, -lower_h, upper_h)
    h2 = torch.where(mirror, -upper_h, lower_h)
    z = torch.cat((ratio.log(), sign*slope*5., sign*lift,
                   cp1, cp2, 12.*h1, 12.*h2), 1)
    dx = (q[..., 0]-tail[:, :1])*8.
    dy = (q[..., 1]-tail[:, 1:])*4.
    downstream, upstream = dx.relu(), (-dx).relu()
    # Leading-order wake deflection from incoming velocity and a bound
    # vortex at quarter chord. The circulation proxy uses only wall taps.
    axis = slope*downstream - lift/(4.*math.pi)*torch.log1p(downstream/.75)
    offset = sign*(dy-axis)
    # A smooth, fixed continuation of a wake calibrated downstream.
    width = (.32+downstream).sqrt() * torch.exp(-3.*upstream)
    envelope = (.74+.26*(downstream/.55).clamp_max(1.))*torch.exp(-5.*upstream)
    stretch = (downstream-.55).clamp(-.25, 3.)
    priority = 1.+2.*torch.exp(-((dx-.55)/.65).square())
    return z, ratio.pow(.8), offset, width, envelope, stretch, priority

def _scales(tr):
    return (torch.tensor(tr.xm, dtype=torch.float32), torch.tensor(tr.xs, dtype=torch.float32),
            torch.tensor(np.median(np.linalg.norm(tr.x[:, 0, 3:5], axis=-1)),
                         dtype=torch.float32).clamp_min(1.))


class _Sampler:
    def __init__(self, tr):
        self.keep, self.neighbors, self.conf, self.info = _match(tr)
        self.first = self.keep.cumsum()-self.keep
        self.tr, self.cache = tr, None

    def _prepare(self, device):
        tr = self.tr
        x, q, y = (torch.tensor(v, device=device, dtype=torch.float32)
                   for v in (tr.observations(slice(None)), tr.q, (tr.y-tr.ym)/tr.ys))
        static = _features(x, q, *(v.to(device) for v in _scales(tr)))
        self.cache = (x, q, y, static, torch.tensor(self.conf, device=device))

    def batch(self, rng, batch, device):
        if batch < 2 or batch % 2:
            raise ValueError('even minibatch size required')
        if self.cache is None or self.cache[0].device != torch.device(device):
            self._prepare(device)
        x, q, y, static, conf = self.cache
        a = rng.integers(self.tr.n, size=batch//2)
        j = self.first[a]+rng.integers(self.keep[a])
        i = torch.as_tensor(np.stack((a, self.neighbors[j]), 1).ravel(), device=device)
        ctx = dict(static=tuple(v.index_select(0, i) for v in static),
                   confidence=conf.index_select(0, torch.as_tensor(j, device=device)))
        return x.index_select(0, i), q.index_select(0, i), ctx, y.index_select(0, i)


class Transport(nn.Module):
    """Two positive spreading plumes plus an ambient eddy viscosity.

    The spatial continuation across the unsensed core is a modeling prior,
    shared by both losses. Neither version fits a target-specific latent state.
    """
    def __init__(self, tr, width, paired):
        super().__init__()
        if tr.task not in ('AR', 'AA', 'AG') or tr.name != 'train':
            raise ValueError('only source training statistics are allowed')
        for name, value in zip(('xm', 'xs', 'typical'), _scales(tr)):
            self.register_buffer(name, value)
        self.register_buffer('origin', torch.tensor(float(tr.ym[3]/tr.ys[3])))
        self.pair_weight = .5 if paired else 0.
        self.head = nn.Sequential(nn.Linear(35, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, 11))

    def plume(self, static):
        z, multiplier, offset, width, envelope, stretch, _ = static
        a = self.head(z)
        # Nonnegative eddy viscosity in units of one training s.d. before
        # subtracting the mean. Constrain shifts and spreading under OOD inputs.
        ambient = 2.*torch.sigmoid(a[:, :1]-3.)
        height, radius, bias, tilt, decay = a[:, 1:].reshape(len(a), 1, 2, 5).unbind(-1)
        amplitude = 35.*torch.sigmoid(height-2.65)
        sigma = .014+.165*torch.sigmoid(radius-1.4)
        center = .95*sigma*bias.tanh()+.055*stretch[..., None]*tilt.tanh()
        scale = (sigma*width[..., None]).clamp_min(.002)
        normal = (offset[..., None]-center)/scale
        value = amplitude*torch.exp(-.5*normal.square()+
                                    .4*stretch[..., None]*decay.tanh())
        return multiplier*(ambient+envelope*value.sum(-1))-self.origin

    def forward(self, x, q, ctx=None):
        viscosity = self.plume(_features(x, q, self.xm, self.xs, self.typical))
        return torch.cat((viscosity.new_zeros((*viscosity.shape, 3)), viscosity[..., None]), -1)

    def loss(self, x, q, ctx, y):
        # All arithmetic below is run for both methods, even with lambda=0.
        static = ctx['static']
        err = self.plume(static)-y[..., 3]
        weight = static[-1]
        level = (weight*err.square()).mean()
        delta = err[::2]-err[1::2]
        matched = ctx['confidence'] * (.5*(weight[::2]+weight[1::2]))
        contrast = (matched*delta.square()).mean()
        return level + self.pair_weight*contrast


def sampler(tr):
    return _Sampler(tr)


def build(tr, width, paired):
    return Transport(tr, width, paired)
