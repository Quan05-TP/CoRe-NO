"""Decision with a common floor and separately estimated gains and harms.

For each simulated hidden answer retain the best attainable loss as a
control variate. The 27 observations alone must forecast deviations from
this floor in raw risk. Decompose movement by the strength of the actual
hidden change. These strata are never observed at deployment.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .aperture import COMMON, N, NAMES
from .operator import dense
from .choice import features, LENGTH, FIELDS
from . import path_policy as old

NEW = ("Floor", "NoFloor", "NoPairLoss", "NoStrata", "NoPenalty", "FloorOnly",
       "NoShape", "Downside")
POLICY = NEW + old.POLICY
ORDERS = POLICY + NAMES + ("Source",)
LEVELS = 4


def strata(norm):
    return (norm > .012).long() + (norm > .18).long() + (norm > .8).long()


def supervision(z, original):
    err = z[:, -N:]
    residual = err if original else err - err.amin(1, True)
    delta = err[:, :1]-err
    return torch.stack((residual, delta.relu(), (-delta).relu()), 1)


class Floor(nn.Module):
    def __init__(self, name, d=144):
        super().__init__()
        self.name = name
        self.local = dense(57, d, d)
        self.gram = dense(FIELDS+3, d, d)
        self.refine = dense(d, d, d)
        self.head = nn.Linear(d, LEVELS*(1+3*N)+N)

    def path(self, q):
        x, c = old.channel(q, True)
        h = .5*(self.local(torch.cat((x,c), 1))+self.local(torch.cat((-x,c), 1)))
        if self.name == "NoShape":
            h = h*0.
        h = h + self.gram(torch.cat((features(q), c), 1))
        v = self.head(h+self.refine(h))
        parts = v[:, :-N].reshape(-1, LEVELS, 1+3*N)
        logs = parts[:, :, 1:].reshape(-1, LEVELS, 3, N)
        return parts[:, :, 0], logs-4., v[:, -N:]

    def scores(self, q):
        regime, logvalue, risk = self.path(q)
        value = F.softplus(logvalue)
        if self.name == "NoStrata":
            post = torch.ones_like(regime)/LEVELS
        else:
            post = regime.softmax(1)
        u = (value*post[:, :, None, None]).sum(1)
        e, win, loss = u.unbind(1)
        only = e[:, :1] - e
        paired = win-loss
        combined = .5*(only+paired)
        swing = win + loss
        if self.name == "NoPenalty":
            score = combined
        elif self.name == "FloorOnly" or self.name == "NoPairLoss":
            score = only
        elif self.name == "Downside":
            score = win-1.5*loss
        else:
            score = combined-.06*swing-.12*(only-paired).abs()
        # The baseline action has identically zero change. Neither a
        # softplus approximation to zero nor its uncertainty should price it.
        return torch.cat((0.*score[:, :1], score[:, 1:]), 1), (-2.*risk.clamp(-4., 4.)).exp()


def build(name):
    return Floor(name) if name in NEW else old.build(name)


def objective(net, z, weight=.36):
    if net.name not in NEW:
        return old.objective(net, z, weight)
    regime, logvalue, risk = net.path(z[:, :LENGTH])
    cost = z[:, LENGTH+1:LENGTH+1+N]
    signal = z[:, LENGTH+1+N:LENGTH+2+N]
    tag = strata(signal[:, 0])
    expected = F.softplus(logvalue)
    target = supervision(z, net.name=="NoFloor")
    # Poisson deviance up to terms that do not involve the network.
    # Its population minimizer is the conditional arithmetic mean for
    # nonnegative real targets, regardless of their sampling law.
    score = expected-target[:, None]*expected.clamp_min(1.e-15).log()
    part = score[:, :, 0].mean(-1)
    pair = score[:, :, 1:, 1:].mean((2, 3))
    fit = part + (0. if net.name=="NoPairLoss" else 1.)*pair
    ce = F.cross_entropy(regime, tag)
    if net.name == "NoStrata":
        obs = fit.mean()
        ce = ce*0.
    else:
        obs = fit.gather(1, tag[:, None]).mean()
    total = cost+signal
    label = signal/total.clamp_min(1.e-9)
    recover = F.binary_cross_entropy_with_logits(2.*risk, label, reduction="none")*total
    return obs + .012*ce + .036*recover.mean()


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
