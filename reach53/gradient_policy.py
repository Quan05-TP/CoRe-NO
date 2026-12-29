"""Action value from signed slack in a reverse triangle inequality.

For a pair of estimates i,j and the same simulated truth, d is their
separation, e_i and e_j are errors.  The two nonnegative slacks
(d + e_j - e_i)/2, (d - e_j + e_i)/2 sum to d.  Fit their conditional
means.  Their difference is in physical error units even when the model
is misspecified. Project all pairwise differences onto action potentials.
"""
import torch
from torch import nn
from torch.nn import functional as F
from . import origin_policy as old
from .path_policy import channel
from .choice import features, FIELDS, LENGTH
from .aperture import COMMON, N, NAMES
from .frontier_policy import PAIRS, OFFSET, L
from .horizon_policy import public_unit
from .operator import dense

NEW = ("Slack", "NoDistance", "ReferenceSlack", "SlackReserve")
POLICY = NEW + old.POLICY
ORDERS = POLICY + NAMES + ("Source",)


def targets(z, simple=False):
    i, j = torch.triu_indices(N, N, 1, device=z.device)
    err = z[:, -N:]
    change = err[:, j]-err[:, i]
    move = z[:, OFFSET:OFFSET+L]*(public_unit(z[:, :LENGTH])[:, None]+.01)
    if simple:
        move = change.abs()
    # Protect against floating point subtraction near equality.
    return .5*torch.stack((move+change, move-change), 1).clamp_min(0.)


class Slack(nn.Module):
    def __init__(self, name, d=144):
        super().__init__()
        self.name = name
        edges = torch.zeros(L, N)
        for k, (i, j) in enumerate(PAIRS):
            edges[k, i], edges[k, j] = 1., -1.
        self.register_buffer("edges", edges, persistent=False)
        self.local = dense(57, d, d)
        self.gram = dense(FIELDS+3, d, d)
        self.block = dense(d, d, d)
        self.head = nn.Linear(d, 2*L+N)

    def path(self, x):
        p, q = channel(x, True)
        a = (self.local(torch.cat((p,q), 1))+self.local(torch.cat((-p,q), 1)))*.5
        h = a+self.gram(torch.cat((features(x), q), 1))
        s = self.head(h+self.block(h))
        return F.softplus(s[:, :-N].reshape(-1, 2, L)-5.), s[:, -N:]

    def scores(self, x):
        v, r = self.path(x)
        a, b = v.unbind(1)
        delta = a-b
        value = delta @ self.edges / N
        value = value-value[:, :1]
        if self.name == "ReferenceSlack":
            value = torch.cat((value[:, :1], -delta[:, :N-1]), 1)
        if self.name == "SlackReserve":
            move = (a+b)[:, :N-1]
            value = torch.cat((value[:, :1], value[:, 1:]-.075*move), 1)
        return value, (-2.*r.clamp(-4., 4.)).exp()


def build(name):
    return Slack(name) if name in NEW else old.build(name)


def objective(net, z, weight=.36):
    if net.name not in NEW:
        return old.objective(net, z, weight)
    v, risk = net.path(z[:, :LENGTH])
    label = targets(z, net.name == "NoDistance")
    dev = v-label*v.clamp_min(1.e-15).log()
    cost = z[:, LENGTH+1:LENGTH+1+N]
    signal = z[:, LENGTH+1+N:LENGTH+2+N]
    total = cost+signal
    chance = signal/total.clamp_min(1.e-9)
    cal = F.binary_cross_entropy_with_logits(2.*risk, chance, reduction="none")*total
    return dev.mean()+.028*cal.mean()


@torch.no_grad()
def decide(models, x, prior):
    assert x.ndim == 2 and x.shape[1] == LENGTH
    choices, risks = [], []
    for name in POLICY:
        scores, risk = models[name].scores(x)
        assert torch.isfinite(scores).all() and torch.isfinite(risk).all() and risk.min() >= 0.
        choices.append(scores.argmax(1))
        risks.append(risk)
    constants = torch.arange(N, device=x.device)[None].expand(len(x), N)
    q = torch.cat([torch.stack(choices, 1), constants, prior[x[:, COMMON].long(), None]], 1)
    assert q.shape == (len(x), len(ORDERS))
    return q, torch.stack(risks, 1)
