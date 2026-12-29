"""Conditional spatial signs stratified by radius, with an explicit flat atom.

A zero-centered patch has fifteen signed degrees of freedom. Only simulation
labels supply the radius and angular moments. Inference uses the paid exterior
packet alone, and never evaluates a PDE or reads a case identifier.
"""
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F
from .aperture_reader import Chord
from .operator import dense
from .frames import risk, objective_pair
from .frontier import centered
from .census_fit import train

ARMS = ("Origin", "OneSweep", "NoAtom", "SameLine", "NoShellLoss", "MeanShell",
        "NoRadius", "FreeSign")
RADII = (.012, .04, .125, .4, 1.25, 4., 12.)
K = len(RADII)


def square(x):
    return x.square().mean(-1, True)


def rms(x):
    return square(x).clamp_min(1.e-18).sqrt()


def clip_ball(x):
    # Identity at small vectors up to a cubic error. Never expand a large
    # vector to the sphere, since angular cancellation is meaningful.
    return x * (1. + square(x)).rsqrt()


def target(y, scale, radii):
    # Fixed nodes, randomized interpolation in radius. Including a mass
    # at zero preserves first moments below the smallest nonzero radius.
    a = centered(y) / scale.clamp_min(1.e-20)
    s = square(a).sqrt()
    bins = torch.cat((radii[:1]*0., radii))
    ratio = ((s-bins[:-1])/(bins[1:]-bins[:-1])).clamp(0., 1.)
    probs = torch.cat((1.-ratio[:, :1], ratio[:, :-1]-ratio[:, 1:], ratio[:, -1:]), -1)
    return probs, a / s.clamp_min(1.e-25)


def radial_cost(x, p, u, radii):
    # The second moment of a unit direction is one in norm, giving a Jensen
    # upper proxy for conditional mean distance (at the quantized radii).
    a = x[:, None]-u*radii[None, :, None]
    v = (1.-square(u)).clamp_min(0.)*radii[None, :, None].square()
    dist = (square(a)+v).clamp_min(1.e-18).sqrt().squeeze(-1)
    return p[:, :1]*rms(x) + (p[:, 1:]*dist).sum(1, True)


def solve(p, u, radii, steps=3):
    # Majorize the nonzero terms at x. Keep the nonsmooth atom exact.
    # The quadratic minimizer with an l2 norm penalty is a radial shrink.
    q = u* radii[None, :, None]
    v = (1.-square(u)).clamp_min(0.)*radii[None, :, None].square()
    atom = p[:, :1]
    x = u[:, 0]*0.
    for _ in range(steps):
        dist = (square(q-x[:, None])+v).clamp_min(1.e-18).sqrt()
        h = p[:, 1:, None]/dist
        b = (h*q).sum(1)
        x = b * ((1.-atom/rms(b)).relu()/h.sum(1).clamp_min(1.e-15))
    return x


class Origin(Chord):
    def __init__(self, name, d=192):
        super().__init__("SelfScale", d)
        assert name in ARMS
        self.name = name
        self.scale_paid = True
        self.register_buffer("r", torch.tensor(RADII), persistent=False)
        self.prob = dense(d, 128, K+1)
        self.node = nn.Linear(d, d)
        self.sign = nn.Linear(d, 16*K, bias=False)
        self.velocity = nn.Linear(75, 16*K, bias=False)
        self.attend = nn.Linear(d, K)

    def path(self, packet):
        f, g, t, rough, unit = self.charts(packet)
        x, dx = self.raw(f), self.edge(t)
        h = self.even(torch.cat((x.square().log1p(), (x*dx).asinh(), g), -1))
        for layer in (self.mid, self.end):
            x, h = layer(x, h, "NoProduct")
        a = self.back(self.direct(x)+self.route(dx*(1.+h.tanh())))
        weight = self.back(self.logits(h)).softmax(1)
        field = (a*weight).sum(1)
        dc = field.mean(1, True)
        slope = rough[:, 0].clamp(.04, 2.).sqrt()
        low = centered(field)
        # Normalize predicted scales with the measured temporal roughness.
        scale = unit*slope
        v = x*(1.+self.node(h).tanh())
        z = self.sign(v) + self.velocity(t)
        seq = z.reshape(len(packet), 8, K, 16)
        z = seq.gather(-1, self.revert[None, :, None].expand_as(seq))
        residual = (centered(z)*self.attend(h).softmax(1)[..., None]).sum(1)
        if self.name == "NoRadius":
            residual = residual.mean(1, True).expand_as(residual)
        if self.name == "SameLine":
            axis = low.detach()/rms(low.detach())
            residual = (residual*axis[:, None]).mean(2, True)*axis[:, None]
        unit_sign = clip_ball(low.detach()[:, None]+residual)
        logits = self.prob(h.mean(1))
        probs = logits.softmax(-1)
        mass = probs[:, :1]
        if self.name == "NoAtom":
            probs = torch.cat((0.*mass, mass+probs[:, 1:2], probs[:, 2:]), -1)
        if self.name == "MeanShell":
            estimate = (probs[:, 1:, None]*unit_sign*self.r[None, :, None]).sum(1)
        elif self.name == "FreeSign":
            estimate = (probs[:, 1:, None]*unit_sign).sum(1)
        else:
            estimate = solve(probs, unit_sign, self.r, 1 if self.name=="OneSweep" else 3)
        return dc*unit, low*scale, estimate*scale, scale, unit, logits, unit_sign

    def estimate(self, packet):
        dc, _, value, _, scale, *_ = self.path(packet)
        return (dc+value)/scale.clamp_min(1.e-20), scale


def objective(net, row, weight=.36):
    y = row[:, 77:]
    dc, init, out, scale, unit, logits, u = net.path(row[:, :77])
    a, v = objective_pair(y, (dc+out)/unit, unit)
    _, b = objective_pair(y, (dc+init)/unit, unit)
    def score(z):
        return .8*risk(centered(a), centered(z)) + .2*risk(a, z)
    with torch.no_grad():
        prob, angle = target(y, scale, net.r)
    nll = -(prob*logits.log_softmax(-1)).sum(1)
    ang = ((u-angle[:, None]).square().mean(2)*prob[:, 1:]).sum(1)
    factor = 0. if net.name == "NoShellLoss" else 1.
    return (.45*score(b)+.55*score(v)+factor*(.045*nll+.15*ang)).mean()


if __name__ == "__main__":
    train(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), ARMS, Origin, objective, "field57a")
