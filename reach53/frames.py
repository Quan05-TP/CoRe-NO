"""Shared geometry and normalization for all readers.

The two short indices in each observation are only a compact *encoding*
of positions, sample times and target pitch. No lookup embedding is fitted.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .geometry import CORE, CROSS
from .source import CATALOG


def frames():
    # Each row vector is right-multiplied by one of the D4 matrices.
    rot = np.array([[0, 1], [-1, 0]])
    flip = np.diag([-1, 1])
    return np.stack([np.linalg.matrix_power(rot, k) @ w
                     for k in range(4) for w in (np.eye(2), flip)])


def transform(points):
    x = np.asarray(points) + .5
    out = (x @ frames()).astype('f')
    dist = np.linalg.norm(out[:, :, None, :] - x, axis=-1)
    assert (dist.min(-1) == 0).all()
    return np.argmin(dist, -1)


def dct():
    x = np.cos(np.pi / 4 * (np.arange(4)[:, None] + .5) * np.arange(4))
    x /= np.linalg.norm(x, axis=0)
    keep = sorted(range(16), key=lambda j: ((j // 4) ** 2 + (j % 4) ** 2, j))
    u = np.kron(x, x)[:, keep]
    assert np.allclose(u.T @ u, np.eye(16))
    return u.astype("f")


@lru_cache(maxsize=1)
def geometry():
    core = np.asarray(CORE) + .5
    # Frame row -> global index of the corresponding sample. The central
    # target mapping has an exact inverse also on staggered layouts.
    perm = transform(CROSS.sites()[:24])
    perm = np.column_stack([perm, np.full(8, 24)])
    target = transform(CORE)
    order, pos, meta = [], [], []
    for layout, action in CATALOG:
        a = np.full((5, 25), 75, dtype='int64')
        idx = layout.ids(action)
        loc = list(idx) if layout.frames == 5 else list(range(25))
        a[-layout.frames:, loc] = np.arange(75).reshape(layout.frames, -1)
        xy = np.zeros((25, 2), dtype='f')
        xy[loc] = layout.xy(action) + .5
        assert np.array_equal(np.sort(a[a != 75]), np.arange(75))
        order.append(a)
        pos.append(xy)
        meta.append((layout.frames, layout.step))
    xy = np.stack(pos)
    # In a local chart, global input coordinates are transformed back.
    coords = xy[:, perm] @ frames().transpose(0, 2, 1)[None]
    assert np.allclose((core @ frames())[:, :, :], core[target])
    return dict(order=np.stack(order), xy=xy, coords=coords.astype('f'), perm=perm,
                back=np.argsort(target, axis=-1), meta=np.array(meta, 'f'),
                unit=dct(), core=core.astype("f"))


class Public(nn.Module):
    def __init__(self):
        super().__init__()
        for key, val in geometry().items():
            self.register_buffer(key, torch.from_numpy(val), persistent=False)

    def forward(self, packet, valid=None, last=False):
        # Five times x twenty-five sites padded *after* the purchase.
        inp, code, dt = packet[:, :75], packet[:, 75].long(), packet[:, 76:77]
        n = len(inp)
        order = self.order.index_select(0, code).reshape(n, 125)
        index = order.clamp_max(74)
        ok = order != 75
        if valid is not None:
            ok = ok & valid.gather(1, index)
        if last:
            ok = ok & (order >= 75 - (self.meta[code, :1] == 3).float() * 10 - 15)
        m = ok.float().reshape(n, 5, 25)
        a = torch.where(ok, inp.gather(1, index), 0.).reshape(n, 5, 25)
        mean = a.sum((1, 2), True) / m.sum((1, 2), True).clamp_min(1.)
        a = (a - mean) * m
        unit = ((a * a).sum((1, 2), True) / m.sum((1, 2), True).clamp_min(1.)).clamp_min(1.e-28).sqrt()
        x = a / unit
        dm = m[:, 1:] * m[:, :-1]
        delta = torch.diff(x, dim=1) * dm
        if packet.shape[1]==84:
            # Local secant rates at the actual observation gaps. No
            # interpolation or resampling of the measured field.
            delta=delta/packet[:,77:81,None]
        energy = (delta * delta).sum((1, 2), True) / dm.sum((1, 2), True).clamp_min(1.)
        rate = torch.ones_like(energy) if last else (energy + .000004).sqrt()
        z = torch.cat([x, delta / rate], 1)
        stamp = self.meta.index_select(0, code)
        scale = unit * rate / (1. if last else stamp[:, 1, None, None])
        # Native time and sample step supplied to all branches.
        timing = torch.cat((dt.log() / 4., stamp[:, 1:2] - 1., stamp[:, :1] / 5.,
                            rate.flatten(1).log() * .25), 1)
        return z, m, code, timing, scale

    def orient(self, z, m, code, timing):
        n = len(z)
        v = z.index_select(2, self.perm.flatten()).reshape(n, 9, 8, 25).transpose(1, 2)
        pos = self.coords.index_select(0, code) / 16.
        valid = m[:, -1].index_select(1, self.perm.flatten()).reshape(n, 8, 25)
        meta = torch.cat((pos.flatten(2), valid, timing[:, None].expand(-1, 8, -1)), 2)
        line = v[:, :, :, :24].reshape(n, 8, 9, 4, 6)
        near, far = line[..., :4], line[..., 4:]
        diff = torch.diff(near, dim=-1)
        edge = torch.cat([diff, torch.diff(diff, dim=-1), near[..., 1:3] - far,
                          torch.diff(far, dim=-1)], -1)
        return v.flatten(2), meta, edge.flatten(2), near[:, :, :, 0].flatten(2)

    def undo(self, x):
        return x.gather(3, self.back[None, :, None, :].expand_as(x))


def risk(y, out, eps=1.e-5):
    return ((y - out).square().mean(-1) + eps).sqrt()


def objective_pair(labels, out, gain, limit=12.):
    """Training-only weight. Leave the fitted and evaluated estimand unchanged.

    The exterior can be *exactly* constant for a nonzero interior target.
    Weight both sides of the residual by one bounded inverse scale. This
    removes the 1e14 loss spikes without truncating just the response.
    """
    floor = labels.detach().square().mean(-1, True).sqrt() / limit
    denom = torch.maximum(gain, floor)
    return labels / denom, out * (gain / denom)


def split(y):
    mean = y.mean(-1, True)
    return mean, y - mean


def bands(y, basis):
    v = y @ basis
    return torch.stack((v[..., 0].square(), v[..., 1:3].square().sum(-1),
                        v[..., 3:].square().sum(-1)), -1) / 16.


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.public = Public()

    def forward(self, packet, valid=None):
        out, gain, _ = self.estimate(packet, valid)
        if packet.shape[1]==84:
            gain=gain*packet[:,81:84,None]
        return out * gain

    def loss(self, batch):
        out, gain, _ = self.estimate(batch[:, :77])
        target, fitted = objective_pair(batch[:, 77:].reshape(-1, 3, 16), out, gain)
        return risk(target, fitted).mean()
