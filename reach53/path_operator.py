"""Exterior-conditioned spatial median with a learned vector field of corrections.

All fitted directions and all query-dependent weights use the same paid
75 readings. The 15-dimensional contrast is never restricted to a fixed
plane. The estimates operate on the quotient by the constant field.
"""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .aperture_reader import Chord, scale
from .census_fit import train
from .frontier import centered
from .frames import objective_pair, risk
from .operator import dense

ARMS = ("FieldStep", "NoSignFit", "FixedPoint", "NoIterate", "ScalarOnly", "NoSpread",
        "NoSkips", "PlainVector")
K = 5


def length(x):
    return x.square().mean(-1, keepdim=True).clamp_min(1.e-16).sqrt()


def kernels(query, poles, probability, radii):
    """Normalized gradient and majorization curvature for a convex smoothed risk."""
    offset = query[:, None] - poles
    distances = (offset.square().mean(-1) + radii.square()).clamp_min(1.e-12).sqrt()
    w = probability / distances
    return (offset*w[..., None]).sum(1), w.sum(1, keepdim=True)


def distance(query, poles, probability, radii):
    d = (query[:, None] - poles).square().mean(-1) + radii.square()
    return (probability*d.clamp_min(1.e-12).sqrt()).sum(1)


def transport(start, poles, prob, radii, steps=3):
    x = start
    for _ in range(steps):
        derivative, curvature = kernels(x, poles, prob, radii)
        x = x - derivative / curvature.clamp_min(1.e-12)
    return x


class Field(Chord):
    def __init__(self, name, d=192):
        assert name in ARMS
        super().__init__("SelfScale", d)
        self.name = name
        self.scale_paid = True
        self.pole = nn.Linear(d, K*16, bias=False)
        self.gate = dense(d, 160, K*2)
        self.skip = nn.Linear(75, K*16, bias=False)
        self.node = nn.Linear(d, d)
        self.bias = nn.Linear(d, 1)

    def path(self, p):
        f, g, dt, rough, unit = self.charts(p)
        # Match the exact all-station normalization of SelfScale.
        slope = rough
        x = self.raw(f)
        t = self.edge(dt)
        state = self.even(torch.cat((x.square().log1p(), (x*t).asinh(), g), -1))
        for layer in (self.mid, self.end):
            x, state = layer(x, state, "NoProduct")
        main = self.back(self.direct(x) + self.route(t*(1.+state.tanh())))
        scores = self.back(self.logits(state))
        roughness = slope[:, 0].clamp(.04, 2.).sqrt()
        original = (main*scores.softmax(1)).sum(1)
        dc = original.mean(1, True)
        start = centered(original) * roughness
        # The state is even, the responses are odd. Align every support
        # vector over orientations *before* deciding how far to move.
        sign = x * (1.+self.node(state).tanh())
        z = self.pole(sign) + (0. if self.name == "NoSkips" else 1.)*self.skip(dt)
        z = z.reshape(len(p), 8, K, 16)
        z = z.gather(3, self.revert[None, :, None].expand_as(z))
        weights = self.bias(state).softmax(1)[:, :, None]
        residual = centered((z*weights).sum(1)) * roughness[:, None]
        anchor = start.detach()
        if self.name == "ScalarOnly":
            a = anchor / length(anchor)
            residual = (residual*a[:, None]).mean(-1, True) * a[:, None]
        logits, logwidth = self.gate(state.mean(1)).chunk(2, -1)
        spread = (F.softplus(logwidth-1.5)+.007) * roughness
        if self.name == "NoSpread":
            spread = .01*roughness + 0.*spread
        # The first support is a narrow constant patch, the others have
        # independently learned signs in all fifteen centered directions.
        raw = anchor[:, None] + residual
        poles = torch.cat((raw[:, :1]*0., raw[:, 1:]), 1)
        widths = torch.cat((spread[:, :1]*0. + .003*roughness, spread[:, 1:]), 1)
        prob = logits.softmax(-1)
        if self.name == "FixedPoint":
            value = transport(anchor, poles, prob, widths, 1)
        elif self.name == "NoIterate":
            value = (poles*prob[:, :, None]).sum(1)
        else:
            value = transport(anchor, poles, prob, widths)
        if self.name == "PlainVector":
            value = start + 0.*value
        return dc, start, value, unit, poles, prob, widths

    def estimate(self, packet):
        dc, _, v, u, *_ = self.path(packet)
        return dc + v, u


def objective(net, row, weight=.36):
    y = row[:, 77:]
    dc, initial, est, s, poles, prob, width = net.path(row[:, :77])
    a, v = objective_pair(y, est+dc, s)
    _, b = objective_pair(y, initial+dc, s)
    task = .8*risk(centered(a), centered(v)) + .2*risk(a, v)
    prior = .8*risk(centered(a), centered(b)) + .2*risk(a, b)
    # The probe set may depend on the packet. Stop all gradients through
    # its construction. Never choose the probe with a training answer.
    start = initial.detach()
    end = est.detach()
    probe = torch.stack((start*0., start, end, 1.6*start, 2*end-start), 1)
    off = probe[:, :, None] - poles[:, None]
    dist = (off.square().mean(-1) + width[:, None].square()).clamp_min(1.e-12).sqrt()
    pred = (off*(prob[:, None] / dist)[..., None]).sum(2)
    with torch.no_grad():
        target = centered(y-y[:, :1]) / s.clamp_min(1.e-14)
        dy = probe - target[:, None]
        actual = dy / (dy.square().mean(-1, True) + 9.e-6).sqrt()
    sign_loss = (pred-actual).square().mean((1, 2))
    gamma = 0. if net.name in ("PlainVector", "NoSignFit") else .12
    return (.5*task + .5*prior + gamma*sign_loss).mean()


if __name__ == "__main__":
    train(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), ARMS, Field, objective, "field56a")
