"""Distance-dependent continuation and cross-validated reliability.

The kernels interpolate the exterior *increment* at multiple spatial
scales. They also predict a held-out exterior reading without access to
that reading. These are directional features, not additional observations.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .frames import geometry, dct, risk, split, bands
from .operator import Reach, dense
from .source import CATALOG

WIDTHS = (1.2, 2.7, 5.4, 10., 20., 40.)
NAMES = ("Bridge", "BlindScale", "NoProbe", "NoBranch", "NoModes", "EnergyBridge",
         "BasisOnly", "BranchOnly", "BridgeFlat", "BridgeLast", "BridgeUniform")


def solve(xy, target, length, noise):
    """Ordinary shrinkage with an unknown stationary background.

    Fit zero-centered *changes*. Do not enforce a constant extension when
    both the center and all measured sites are farther apart than the scale.
    """
    allxy = np.concatenate([xy, target])
    r = np.linalg.norm(allxy[:, None] - allxy[None], axis=-1) / length
    k = np.exp(-.5*r*r) * .78 + .22*(1 + 2*r)*np.exp(-2*r)
    n = len(xy)
    obs = k[:n, :n] + noise*np.eye(n)
    p = np.linalg.inv(obs)
    rec = p @ k[:n, n:]
    loo = np.eye(n) - p / np.diag(p)
    cov = k[n:, n:] - k[n:, :n] @ rec
    q = dct().astype(float)
    modes = np.diag(q.T @ cov @ q)
    assert modes.min() >= -1.e-7 and np.abs(np.diag(loo)).max() < 1.e-8
    var = np.array([modes[0], modes[1:3].sum(), modes[3:].sum()])/16.
    return rec, loo, var, 1./np.diag(p)


def kernels(xy, valid):
    target = geometry()["core"].astype(float)
    records = []
    for l in WIDTHS:
        rec, loo, var, leave = solve(xy[valid].astype(float), target, l, .003)
        w = np.zeros((25, 41))
        w[valid, :16] = rec
        w[:, 16:][np.ix_(valid, valid)] = loo
        sd = np.ones(25)
        sd[valid] = leave
        records.append((w, var, sd))
    return tuple(np.stack(v).astype("f") for v in zip(*records))


@lru_cache(maxsize=1)
def prior():
    g = geometry()
    mats, ids = [], []
    lookup = {}
    for i in range(len(CATALOG)):
        xy = g["xy"][i]
        valid = (g["order"][i, -1] != 75)
        key = (xy.tobytes(), valid.tobytes())
        if key not in lookup:
            lookup[key] = len(mats)
            mats.append(kernels(xy, valid))
        ids.append(lookup[key])
    return np.asarray(ids), *(np.stack(a) for a in zip(*mats))


class Continuation(nn.Module):
    def __init__(self):
        super().__init__()
        for k, v in zip(["ids", "est", "var", "test"], prior()):
            self.register_buffer(k, torch.as_tensor(v), persistent=False)

    def forward(self, d, code, valid):
        q = self.ids.index_select(0, code)
        w = self.est.index_select(0, q)
        uncertainty = self.var.index_select(0, q)
        held = self.test.index_select(0, q)
        # d is [B,2,25]. Each history is observed at the occupied sites.
        # Missing sites are zeroed by the reader. No hidden values are used.
        z = torch.matmul(d[:, None], w)
        pred = z[..., :16]
        err = (z[..., 16:] - d[:, None]) * valid[:, None, None]
        scaled = err / held.sqrt()[:, :, None]
        loglik = .5*(scaled.square() + held.log()[:, :, None])
        denom = valid.sum(1, True)[:, :, None].clamp_min(1.)
        reliability = (loglik * valid[:, None, None]).sum(-1) / denom
        return pred, uncertainty, reliability, scaled


class Bridge(Reach):
    """Estimate a bank of continuations and resolve them with exterior tests."""
    def __init__(self, kind="Bridge", d=192):
        super().__init__("SingleHead", d)
        self.variant = kind
        self.kind = "EnergyOnly" if kind == "EnergyBridge" else "SingleHead"
        self.continuation = Continuation()
        self.select = dense(2*d + 6*8 + 4, 160, 3*3*7)
        self.disp = nn.Linear(6*6, 3*6, bias=False)
        self.mixrisk = dense(2*d+18+6*5, 160, 27)
        del self.error

    def estimate(self, packet, valid=None):
        p = self.public
        k = self.variant
        z, m, code, time, scale = p(packet, valid, k == "BridgeLast")
        v, meta, edge, line = p.orient(z, m, code, time)
        x = self.raw(torch.cat((v, edge), -1))
        a = self.line(line)
        prod = a.square().log1p() if self.kind == "EnergyOnly" else (x*a).asinh()
        h = self.state(torch.cat([x.square().log1p(), prod, meta], -1))
        u, c = self.first(x, h, self.kind)
        w, e = self.second(u, c, self.kind)
        branch = self.free(w) + self.local(a * (1. + e.tanh()))
        charts = p.undo(branch.view(len(z), 8, 3, 16))
        scores = p.undo(self.score(e).view_as(charts))
        if k == "BridgeUniform":
            scores = scores*0.
        raw = (scores.softmax(1) * charts).sum(1)
        raw_components = raw @ p.unit
        pred, var, test, residual = self.continuation(z[:, -2:], code, m[:, -1])
        # Phase coordinates: current and preceding spatial interpolants,
        # plus the alternating normal derivative in a short temporal stencil.
        if k == "NoProbe":
            test = test * 0.
            residual = residual * 0.
        if k == "BlindScale":
            var = var * 0.
        change = pred[:, :, 1] - pred[:, :, 0]
        mode = pred[:, :, 1] @ p.unit
        drift = change @ p.unit
        energy = bands(pred[:, :, 1], p.unit)
        score = torch.cat([var, test.asinh(), energy.log1p()], -1)
        pooled = torch.cat([e.mean(1), e.square().mean(1).log1p()], -1)
        logits = self.select(torch.cat([pooled, score.flatten(1), time], -1)).view(-1, 3, 3, 7)
        # Signed time extrapolation is suppressed by learned scales when
        # the previous increment carries little complementary information.
        phase = torch.cat([test.asinh(), var.log1p(),
                           (residual[:, :, 0]*residual[:, :, 1]).mean(2, True).asinh()], 2)
        accel = self.disp(phase.flatten(1)).view(-1, 3, 6).tanh()
        pri = mode[:, None] + accel[:, :, :, None]*drift[:, None]
        if k == "BranchOnly":
            pri = pri*0.
        if k == "NoBranch":
            raw_components = raw_components*0.
        if k == "NoModes":
            logits = logits.mean(2, True).expand_as(logits)
        # The linear channel has identity gain at initialization and
        # remains available even where all interpolation kernels fail.
        coeff = (logits[..., :1]*.25 + .8).clamp(0., 1.6)
        weights = logits[..., 1:].softmax(-1)
        shrink = logits[..., :1].sigmoid()
        if k == "BasisOnly":
            coeff = coeff * 0.
        blend = (weights * (1. - coeff*.55) * shrink) @ pri
        def part(j, begin, end):
            return (coeff[:, :, j] * raw_components[:, :, begin:end] +
                    blend[:, :, j, begin:end])
        y = torch.cat((part(0, 0, 1), part(1, 1, 3), part(2, 3, 16)), -1) @ p.unit.T
        with torch.no_grad():
            spread = bands(charts - y[:, None], p.unit).mean(1)
            amp = bands(y, p.unit)
            features = torch.cat([pooled, spread.flatten(1).log1p(), amp.flatten(1).log1p(),
                                  score[:, :, :5].flatten(1)], -1)
        conf = self.mixrisk(features).reshape(len(z), 3, 3, 3)
        return y, scale, conf
