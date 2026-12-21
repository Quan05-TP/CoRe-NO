"""H10 source-learned spatial dictionaries and per-query modal identification.

Inputs are five exterior scalar frames [B,5,15], paired row/column coordinates
[15,2] or [B,15,2] on a 20x20 grid, and an optional same-information prior
[B,2,100]. Outputs are the two future fields and positive calibration scores in
the same units. All operations are batch-independent and CUDA-graph compatible.
"""
import math

import torch
from torch import nn


VARIANTS = ("full", "static", "single", "blind", "direct")


def _mlp(n, out, width=32):
    return nn.Sequential(nn.Linear(n, width), nn.SiLU(), nn.Linear(width, out))


def _inverse(h, ridge, eye):
    """Ridge inverse of per-query feature matrix via Newton-Schulz on SPD."""
    ht = h.transpose(-1, -2)
    m = ht @ h + ridge * eye
    v = eye / m.abs().sum(-1, keepdim=True).amax(-2, keepdim=True)
    for _ in range(10):
        v = v @ (2 * eye - m @ v)
    return v @ ht


def _complex_mul(a, b):
    r, i = a.unbind(-1)
    p, q = b.unbind(-1)
    return torch.stack((r*p-i*q, r*q+i*p), -1)


def _fit_pole(z, default, penalty):
    """Regularized scalar complex Koopman fit, independent for each pair."""
    prev, nxt = z[..., :-1, :, :], z[..., 1:, :, :]
    a, b = prev.unbind(-1)
    u, v = nxt.unbind(-1)
    numerator = torch.stack((a*u + b*v, a*v - b*u), -1).sum(-3)
    power = (a.square() + b.square()).sum(-2).unsqueeze(-1)
    pole = (numerator + penalty * default) / (power + penalty)
    return pole / pole.square().sum(-1, keepdim=True).clamp_min(1.).sqrt()


class ModalOperator(nn.Module):
    """Mixture of global modes and localized packets with target-specific trust."""

    def __init__(self, variant="full"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("unknown variant " + str(variant))
        self.variant = variant
        # The first dictionary covers the fundamental harmonics. The two
        # elongated dictionaries separate long and short correlation lengths.
        base = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [1., -1.], [2., 1.]])
        strip = torch.tensor([[.35, 1.], [.5, 2.], [0., 3.], [-.45, 4.], [1., 0.]])
        wave = torch.tensor([[1., 2.], [2., 0.], [1., -2.], [3., 1.], [2., -3.]])
        k = torch.stack((base, wave, strip, strip.flip(-1), base, base, wave, wave))
        centers = [[0., 0.]]*4 + [[-3., 0.], [3., 0.], [0., -3.], [0., 3.]]
        self.groups = 1 if variant == "single" else len(centers)
        g = self.groups
        self.register_buffer("base", k[:g] * (math.pi / 10))
        self.register_buffer("center", torch.tensor(centers[:g]))
        self.register_buffer("local", (torch.arange(g) >= 4).float()[:, None])
        self.register_buffer("dest", torch.cartesian_prod(*[torch.arange(5., 15.)]*2) - 9.5)
        self.register_buffer("eye", torch.eye(10))
        self.shift = nn.Parameter(torch.zeros(g, 5, 2))
        self.offset = nn.Parameter(torch.zeros(g, 5, 2))
        self.band = nn.Parameter(torch.zeros(g, 5))
        self.decay = nn.Parameter(torch.zeros(g, 5))
        self.phase = nn.Parameter(torch.zeros(g, 5))
        self.precision = nn.Parameter(torch.zeros(g, 5), requires_grad=variant != "static")
        self.ridge = nn.Parameter(torch.zeros(g, 1, 1))
        self.prob = nn.Parameter(torch.zeros(g))
        # Frequency shifts use permutation-invariant exterior statistics only.
        self.adapt = _mlp(7, 10*g)
        self.mix = _mlp(7, 1)
        self.trust = _mlp(12, 2)
        if variant == "direct":
            self.trust.requires_grad_(False)
        # Retain an active modal path at step zero with conservative prior mixing.
        with torch.no_grad():
            self.adapt[-1].weight.mul_(.25)
            self.adapt[-1].bias.zero_()
            self.trust[-1].weight.mul_(.25)
            self.trust[-1].bias.fill_(-1.)

    def _basis(self, x, xy):
        # Learn the same spatial functions at sensors and prediction locations.
        n = len(x)
        if xy.ndim == 2:
            xy = xy.unsqueeze(0).expand(n, -1, -1)
        if xy.shape != (n, 15, 2):
            raise ValueError("expected [15,2] or [B,15,2] site coordinates")
        p = xy.to(dtype=x.dtype) - 9.5
        v = x[:, 1:] - x[:, :-1]
        stats = torch.cat((v.square().mean(-1),
                           (x[:, -1].unsqueeze(-1) * p).mean(1) / 5.,
                           x.square().mean((1, 2))[:, None]), -1)
        delta = self.adapt(stats.asinh()).view(n, self.groups, 5, 2)
        freq = self.base + .13 * (self.shift + delta).tanh()
        points = torch.cat((p, self.dest[None].expand(n, -1, -1)), 1)[:, None]
        phase = points @ freq.transpose(-1, -2)
        centers = self.center[:, None] + 2 * self.offset.tanh()
        d2 = (points.square().sum(-1, keepdim=True)
              + centers.square().sum(-1).unsqueeze(-2)
              - 2 * points @ centers.transpose(-1, -2))
        width = 2.8 + 3.5 * self.band.sigmoid()
        amp = (-.5 * d2 * (self.local / width.square()).unsqueeze(-2)).exp()
        phi = torch.stack((amp * phase.cos(), amp * phase.sin()), -1).flatten(-2)
        return phi[:, :, :15], phi[:, :, 15:]

    def _model(self, x, xy, prior):
        if x.ndim != 3 or x.shape[1:] != (5, 15):
            raise ValueError("expected five frames at 15 sites")
        if prior is not None and prior.shape != (len(x), 2, 100):
            raise ValueError("expected normalized prior [B,2,100]")
        if xy.device != x.device:
            raise ValueError("coordinates and values must be on the same device")
        mean = x.mean((1, 2), keepdim=True)
        z = x - mean
        h, d = self._basis(z, xy)
        w = _inverse(h, .16 + .65*self.ridge.sigmoid(), self.eye)
        # Project five snapshots jointly into a common coordinate system.
        state = (z[:, None] @ w.transpose(-1, -2)).unflatten(-1, (5, 2))
        default = torch.stack((self.phase.cos(), self.phase.sin()), -1)
        default = default * (.4 + .59*self.decay.sigmoid()).unsqueeze(-1)
        penalty = (.005 + .18*self.precision.sigmoid()).unsqueeze(-1)
        if self.variant == "static":
            pole = default.unsqueeze(0).expand(len(x), -1, -1, -1)
        else:
            pole = _fit_pole(state, default, penalty)
        temporal = _complex_mul(state[:, :, :-1], pole[:, :, None])
        fit = (temporal - state[:, :, 1:]).square().mean((2, 3, 4))
        rec = (state.flatten(-2) @ h.transpose(-1, -2) - z[:, None])
        residual = rec.square().mean((2, 3))
        motion = (rec[:, :, 1:] - rec[:, :, :-1]).square().mean((2, 3))
        activity = (x[:, 1:]-x[:, :-1]).square().mean((1, 2))
        power = state.square().mean((2, 3, 4))
        err = motion / (.01 + activity[:, None])
        feats = torch.stack((fit / (.01 + power), power, residual, err,
                             pole[..., 0].mean(-1), pole[..., 1].abs().mean(-1),
                             activity[:, None].expand_as(power)), -1)
        logits = self.mix(feats.asinh()).squeeze(-1) + self.prob - residual - .5*err
        weights = logits.softmax(1)

        # Roll out two common laws into *target* coordinates. Transforming
        # the readout rather than the state exposes the conditional noise map.
        p = torch.stack((pole, _complex_mul(pole, pole)), 2)
        a, b = p.unbind(-1)
        u, v = d.unflatten(-1, (5, 2)).unbind(-1)
        c = u[:, :, None] * a.unsqueeze(-2) + v[:, :, None] * b.unsqueeze(-2)
        s = v[:, :, None] * a.unsqueeze(-2) - u[:, :, None] * b.unsqueeze(-2)
        readout = torch.stack((c, s), -1).flatten(-2)
        path = (readout.flatten(2, 3) @ w).unflatten(2, (2, 100))
        forecast = (path @ z[:, None, None, -1, :, None]).squeeze(-1)
        wgt = weights[:, :, None, None]
        modal = (wgt * forecast).sum(1) + mean
        # Conditional noise amplification includes the derivative of the
        # shared mean across all 75 inputs. Freeze dictionary, poles and
        # mixture weights, so this is not a full nonlinear Jacobian.
        variance = (wgt * (forecast - (modal - mean)[:, None]).square()).sum(1)
        noise = path.square().sum(-1) + (1 - path.sum(-1).square()) / 75.
        noise2 = (wgt * noise).sum(1)
        dpath = path[:, :, 1] - path[:, :, 0]
        dnoise = dpath.square().sum(-1) - dpath.sum(-1).square() / 75.
        dnoise2 = (weights[:, :, None] * dnoise).sum(1)
        # Per-target unresolved response from replacing I by W H, including
        # attenuation due to regularization even on observed directions.
        unresolved = readout - (path.flatten(2, 3) @ h).unflatten(2, (2, 100))
        def ratio(a, b):
            return a.square().sum(-1) / (1.e-5 + b.square().sum(-1))
        missing = (wgt * ratio(unresolved, readout)).sum(1)
        dm2 = ratio(unresolved[:, :, 1] - unresolved[:, :, 0],
                    readout[:, :, 1] - readout[:, :, 0])
        dmissing = (weights[:, :, None] * dm2).sum(1)
        dv = forecast[:, :, 1] - forecast[:, :, 0]
        diff = modal[:, 1] - modal[:, 0]
        dvar = (weights[:, :, None] * (dv - diff[:, None]).square()).sum(1)
        spread = (variance + 1.e-8).sqrt()
        gain = (noise2 + 1.e-8).sqrt()
        # The fixed floors are relative to the normalized exterior scale.
        mismatch = (weights * residual).sum(1)
        vel = (.001 + activity).sqrt()[:, None]
        level_scale = (.0025 + variance + .0025*noise2 + .05*mismatch[:, None, None]
                       + .05*missing).sqrt()
        motion_scale = (.0001 + dvar + .0025*dnoise2
                        + .05*(mismatch[:, None] + dmissing)*vel.square()).sqrt()
        if prior is None or self.variant == "direct":
            ref = mean.expand(-1, 2, 100)
        else:
            ref = prior
        mid0, diff0 = ref.mean(1), ref[:, 1]-ref[:, 0]
        mid1 = modal.mean(1)
        dm, dd = mid1-mid0, diff-diff0
        risk = torch.stack((spread.mean(1), gain.mean(1), missing.mean(1),
                            motion_scale / vel, (dnoise2 + 1.e-8).sqrt(), dmissing), -1)
        if self.variant == "blind":
            risk = torch.zeros_like(risk)
        trust_features = torch.stack((dm.abs(), dd.abs()/vel, (mid0-mean[:, 0]).abs(),
                                      diff0.abs()/vel, vel.expand_as(dm),
                                      mismatch[:, None].expand_as(dm)), -1)
        adj = self.trust(torch.cat((trust_features, risk), -1).asinh())
        risk_penalty = risk[..., :3].sum(-1), risk[..., 3:].sum(-1)
        gate = (adj - .6*torch.stack(risk_penalty, -1)).sigmoid()
        if prior is None or self.variant == "direct":
            # The direct control has no initial prediction to blend with.
            pred = modal
        else:
            mid = mid0 + gate[..., 0]*dm
            delta = diff0 + gate[..., 1]*dd
            pred = torch.stack((mid-.5*delta, mid+.5*delta), 1)
        details = dict(weights=weights, poles=pole, spread=spread, noise_gain=gain,
                       motion_scale=motion_scale, gate=gate, modal=modal,
                       mismatch=mismatch, unresolved=missing, motion_unresolved=dmissing)
        return pred, level_scale, details

    def forward(self, x, xy, prior=None):
        return self._model(x, xy, prior)[:2]

    def diagnostics(self, x, xy, prior=None):
        return self._model(x, xy, prior)[2]
