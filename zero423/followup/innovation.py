"""A readout linear in cross-fitted wall pressure innovations. AirfRANS adapter."""
import numpy as np
import torch
from torch import nn
from baselines import GeometryFNO
from network import ResponseOperator


class Intervention(ResponseOperator):
    """Switch source and target private factors separately at fixed weights."""
    no_source = no_target = mse_only = False

    def moments(self, x, q, ctx=None):
        self._first = True
        return super().moments(x, q, ctx)

    def rows(self, x, q):
        disable = self.no_target if self._first else self.no_source
        self._first = False
        m, n, f, b, ob = super().rows(x, q)
        if disable:
            b = torch.zeros_like(b)
            if ob is not None:
                ob = ob[0], torch.zeros_like(ob[1]), ob[2]
        return m, n, f, b, ob

    def loss(self, x, q, ctx, y):
        if self.mse_only:
            return (self(x, q, ctx) - y).square().mean()
        return super().loss(x, q, ctx, y)


def descriptors(t):
    # Inputs are chord positions, normals and inflow. No pressure or tap flag.
    u, v = t[:, 0, 3:5].unbind(1)
    return torch.cat((torch.stack((u, v, u*u, u*v, v*v), 1),
                      t[:, :, 1:2].flatten(1), t[:, :, 5:7].flatten(1)), 1)


def fold(t):
    # Fixed by exogenous driver, including when the model is applied at test time.
    return (t[:, 0, 3]*37 + t[:, 0, 4]*19).floor().long().remainder(5)


class Innovation(nn.Module):
    """Cross-fit expected wall readings, then lift their residual with flow kernels.

    The geometry backbone never sees pressure. The update cannot affect it by
    backpropagation. Each case's expected pressure excludes its entire driver
    fold. Geometry and inflow choose a readout of smoothed harmonic functions,
    localized moments and vector potentials. No bias survives zero innovation.
    """
    def __init__(self, train, width=64):
        super().__init__()
        if train.task != 'AR' or train.name != 'train' or train.din != 9:
            raise ValueError('expected AirfRANS training wall inputs')
        self.anchor = GeometryFNO(train.din, train.dout, width)
        self.register_buffer('ids', torch.arange(7, 240, 15))
        self.register_buffer('scale', torch.tensor([8., 4.]))
        x = torch.from_numpy(train.observations(slice(None)))
        t = x[:, self.ids]
        if not (torch.all(t[..., 7] == 1) and torch.all(x[..., 7].sum(1) == 16)):
            raise ValueError('expected 16 fixed pressure taps')
        d = descriptors(t).double()
        stats, coeffs = [], []
        for i in range(5):
            keep = fold(t) != i
            a, y = d[keep], t[keep, :, 8].double()
            if len(a) < 2:
                raise ValueError('cross-fit fold is empty')
            m, s = a.mean(0), a.std(0).clamp_min(1.e-5)
            z = (a-m)/s
            w = torch.linalg.solve(z.T@z + len(a)*.1*torch.eye(z.shape[1]), z.T@y)
            stats.append(torch.stack((m, s)))
            coeffs.append(torch.cat((w, y.mean(0, keepdim=True))))
        self.register_buffer('stats', torch.stack(stats).float())
        self.register_buffer('coeffs', torch.stack(coeffs).float())
        self.read = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width),
                                  nn.SiLU(), nn.Linear(width, 12*train.dout))
        self.register_buffer('alpha', torch.ones(train.dout))

    def innovations(self, t):
        k = fold(t)
        m, s = self.stats[k].unbind(1)
        w = self.coeffs[k]
        z = ((descriptors(t)-m)/s).clamp(-8., 8.)
        u = (z[:, None]@w[:, :-1]).squeeze(1) + w[:, -1]
        return (t[..., 8]-u)*t[..., 7]

    def lift(self, t, q, z):
        # Metric in physical chord lengths (the input box is not square).
        delta = (q[:, :, None] - t[:, None, :, :2])*self.scale
        dx, dy = delta.unbind(-1)
        r2 = dx.square()+dy.square()
        n = t[:, None, :, 5:7]
        normal = (delta*n).sum(-1)
        tangent = dx*n[..., 1]-dy*n[..., 0]
        features = []
        for h in (.10, .45):
            g = 1./(r2+h*h)
            w = g/g.sum(-1, keepdim=True)
            # Bias-free map of pressure innovations to potential and its
            # derivatives, with an independent normalized local average.
            for a in (w, dx, dy, normal, tangent, g*h*h):
                kernel = w if a is w else g*a*h/16.
                features.append((kernel*z[:, None]).sum(-1))
        xy = (q-.5)*self.scale
        d = r2.amin(-1, keepdim=True).sqrt()
        u = t[:, :1, 3:5].expand(-1, q.size(1), -1)
        h = torch.cat((xy, xy.square(), u, d, (-3*d).exp()), -1)
        weights = self.read(h).unflatten(-1, (-1, 12))
        return (weights*torch.stack(features, -1).unsqueeze(2)).sum(-1)

    def parts(self, x, q, permuted=False, missing=False):
        t = x[:, self.ids]
        z = self.innovations(t)
        if permuted:
            z = z.roll(4, 1)
        if missing:
            z = torch.zeros_like(z)
        driver = torch.cat((x[..., :8], torch.zeros_like(x[..., 8:])), -1)
        return self.anchor(driver, q), self.lift(t, q, z)

    def forward(self, x, q, ctx=None):
        base, correction = self.parts(x, q)
        return base + correction*self.alpha

    def loss(self, x, q, ctx, y):
        base, correction = self.parts(x, q)
        return (y-base).square().mean() + (y-base.detach()-correction).square().mean()


def shrink(cross, energy):
    """One row per group. One-sided SE penalty is a heuristic, not coverage."""
    if len(cross) < 2 or cross.shape != energy.shape:
        raise ValueError('invalid validation moments')
    lower = cross.mean(0)-1.645*cross.std(0, ddof=1)/np.sqrt(len(cross))
    return np.clip(lower/np.maximum(energy.mean(0), 1.e-12), 0., 1.)
