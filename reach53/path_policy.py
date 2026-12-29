"""Pilot-conditioned error potentials in the physical units of the evaluation.

Training pairs all six purchases on the same simulated truth. The instance
offset cancels in both stages of centering. The policy never takes an extra
reading or a simulation regime as input. See PATH_METHOD.md.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .aperture import N, NAMES, COMMON
from .choice import features, FIELDS, LENGTH, magnitude
from .operator import dense
from . import census_policy as old
from .frontier_policy import PAIRS, L

NEW = ("CrossGain", "NoPair", "LocalOnly", "OnlyGram", "NoClock",
       "NoDeviation", "Margin", "MotionOnly")
POLICY = NEW + old.POLICY
ORDERS = POLICY + NAMES + ("Source",)


def channel(q, clock):
    x = q[:, :COMMON].reshape(-1, 3, 9)
    y = (x - x.mean((1, 2), True)).flatten(1)
    a = x[:, 1:] - x[:, :-1]
    v = magnitude(a.flatten(1))
    z = y / magnitude(y)
    d = a / v[:, None]
    accel = d[:, 1] - d[:, 0]
    # Public cadence, pilot amplitude, and log motion are even variables.
    context = torch.cat((q[:, -1:], magnitude(y), v), 1)
    context = .25*context.clamp_min(1.e-10).log().clamp(-24., 24.)
    if not clock:
        context = torch.cat((0.*context[:, :1], context[:, 1:]), 1)
    return torch.cat((z, d.flatten(1), accel), 1), context


class Potentials(nn.Module):
    def __init__(self, name, d=144):
        super().__init__()
        self.name = name
        assert name in NEW
        edges = torch.zeros(L, N)
        for k, (i, j) in enumerate(PAIRS):
            edges[k, i], edges[k, j] = 1., -1.
        self.register_buffer("edges", edges, persistent=False)
        self.fine = dense(54+3, d, d)
        self.coarse = dense(FIELDS+3, d, d)
        self.block = dense(d, d, d)
        self.head = nn.Linear(d, 2*L + 2*N)

    def path(self, q):
        x, c = channel(q, self.name != "NoClock")
        local = .5*(self.fine(torch.cat((x, c), 1)) + self.fine(torch.cat((-x, c), 1)))
        ring = self.coarse(torch.cat((features(q), c), 1))
        h = (0. if self.name == "OnlyGram" else 1.) * local
        h = h + (0. if self.name == "LocalOnly" else 1.) * ring
        v = self.head(h + self.block(h))
        logit, scale, direct, risk = v.split((L, L, N, N), 1)
        return logit, F.softplus(scale-3.), direct-direct.mean(1, True), risk

    def scores(self, q):
        a, b, direct, risk = self.path(q)
        # K_N has Laplacian N I on the zero-sum subspace.
        pair = (a.tanh()*b) @ self.edges / N
        value = .5*(pair + direct)
        if self.name == "NoPair":
            value = direct
        if self.name == "NoDeviation":
            value = pair
        if self.name == "Margin":
            value = value - .15*(pair-direct).abs()
        if self.name == "MotionOnly":
            value = b @ self.edges.abs() / (N-1)
        return value, (-2.*risk.clamp(-4., 4.)).exp()


def build(name):
    return Potentials(name) if name in NEW else old.build(name)


def objective(net, z, weight=.36):
    if net.name not in NEW:
        return old.objective(net, z, weight)
    a, b, u, r = net.path(z[:, :LENGTH])
    e = z[:, -N:]
    truth = e.mean(1, True)-e
    delta = truth @ net.edges.T
    logloss = F.binary_cross_entropy_with_logits(2.*a, (delta > 0.).float(), reduction="none")
    swing = delta.abs()
    contrasts = (swing*logloss + .75*(b-swing).square()).mean(1)
    direct = (truth-u).square().mean(1)
    norm = z[:, LENGTH+1:LENGTH+1+N]
    signal = z[:, LENGTH+1+N:LENGTH+2+N]
    total = norm + signal
    label = signal / total.clamp_min(1.e-9)
    aux = total * F.binary_cross_entropy_with_logits(2.*r, label, reduction="none")
    alpha = 0. if net.name=="NoPair" else 1.
    beta = 0. if net.name=="NoDeviation" else 1.
    return (alpha*contrasts + 2.*beta*direct + .02*aux.mean(1)).mean()


@torch.no_grad()
def decide(models,x,prior):
    assert x.ndim==2 and x.shape[1]==LENGTH
    choices=[]
    risks=[]
    for name in POLICY:
        scores,risk=models[name].scores(x)
        assert torch.isfinite(scores).all()and torch.isfinite(risk).all()and risk.min()>=0.
        choices.append(scores.argmax(1))
        risks.append(risk)
    constants=torch.arange(N,device=x.device)[None].expand(len(x),N)
    q=torch.cat([torch.stack(choices,1),constants,prior[x[:,COMMON].long(),None]],1)
    assert q.shape==(len(x),len(ORDERS))
    return q,torch.stack(risks,1)
