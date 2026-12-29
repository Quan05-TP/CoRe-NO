"""Exterior first jets and a signed, confidence-weighted continuation."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from .aperture import CORE, GAPS, design
from .aperture_reader import normalize
from .origin import Origin, objective
from .census_fit import train

ARMS = ("Gradient", "RawPlane", "SlowPlane", "NoLevel", "NoReject",
        "OnlyPlane", "LearntGate", "ExactOnly")


@lru_cache(maxsize=1)
def banks():
    # Center before padding, so the residual ratios are independent of
    # the number of sites and of the origin of the field.
    out = []
    for gap in GAPS:
        for z in design(gap):
            i = np.flatnonzero((z[:, 2] == 0) & (np.arange(75) != 26))
            j = [np.flatnonzero((z[:, 2] == -1) &
                 (z[:, :2] == z[k, :2]).all(1))[0] for k in i]
            x = z[i, :2] + .5
            assert np.allclose(x.mean(0), 0.) and len(i) <= 32
            basis = np.linalg.pinv(x)
            mat = np.eye(len(x)) - 1./len(x)
            now = np.eye(75)[i]
            delta = now - np.eye(75)[j]
            rem = mat - x @ basis
            def pad(a):
                return np.pad(a, ((0, 32-len(a)), (0, 0)))
            out.append(np.vstack([pad(mat @ now), pad(mat @ delta),
                                  pad(rem @ now), pad(rem @ delta),
                                  (np.asarray(CORE)+.5) @ basis @ delta]).T)
    return torch.as_tensor(np.stack(out), dtype=torch.float32)


def length(x):
    return x.square().sum(1, True).clamp_min(1.e-16).sqrt()


def instruments(p, maps):
    v, size = normalize(p[:, :75])
    a = torch.bmm(v[:, None], maps.index_select(0, p[:, 75].long())).squeeze(1)
    level, diff, res, curve, plane = a.split([32, 32, 32, 32, 16], 1)
    t = v[:, :27].reshape(-1, 3, 9)[:, :, :8]
    e, d = (t-t.mean(2, True)).diff(dim=1).unbind(1)
    u, w = length(level), length(diff)
    return plane*size, length(res)/u, length(curve)/w, w/u, length(e-d)/length(d)


def trust(metrics, name):
    smooth, curve, speed, change = metrics
    s = ((.72-smooth)/.35).clamp(0., 1.)
    k = ((change-.35)/.6).clamp(0., 1.)
    b = ((.9-speed)/.45).clamp(0., 1.)
    # Give the exact linear reproduction limit its own support.
    a = (1.-curve/.22).clamp(0., 1.)
    if name == "SlowPlane":
        k = torch.ones_like(k)
    if name == "NoLevel":
        s = torch.ones_like(s)
    if name == "ExactOnly":
        return a, 1.-a
    c = a+(1.-a)*s*k*b
    r = 1.-.6*k*(1.-b)
    if name == "NoReject":
        r = torch.ones_like(c)
    if name == "OnlyPlane":
        r = torch.zeros_like(c)
    if name == "RawPlane":
        return torch.ones_like(c), torch.zeros_like(c)
    return c, (1.-c)*r


class Gradient(Origin):
    def __init__(self, name):
        assert name in ARMS
        super().__init__("NoRadius")
        self.variant = name
        self.register_buffer("banks", banks(), persistent=False)
        if name == "LearntGate":
            self.gate = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 3))

    def path(self, packet):
        dc, init, out, scale, unit, logits, u = super().path(packet)
        plane, *metrics = instruments(packet, self.banks)
        if self.variant == "LearntGate":
            x = torch.cat(metrics, 1).log1p().clamp_max(8.)
            c, r, _ = self.gate(x).softmax(1).split(1, 1)
        else:
            c, r = trust(metrics, self.variant)
        return dc, init, c*plane+r*out, scale, unit, logits, u


if __name__ == "__main__":
    train(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), ARMS,
          Gradient, objective, "field59a")
