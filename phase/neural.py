"""Conditional Fourier quadratures with learned two-step dynamics.

For each dispersion law and radial band, condition both the in-phase and
quadrature fields on the 75 exterior readings. Rotate and attenuate those
fields twice. The network can adjust phase speed, chirp, decay, amplitude
and law weights but cannot inject an arbitrary learned response field.
At initialization this reduces to evolve.dispersion.predict for Phase.
"""
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from chronos.neural import _geometry
from evolve import dispersion, panel


ARMS = ("Phase", "Bag")


@lru_cache(None)
def _basis():
    xy = np.argwhere(panel.MASK)
    patch = np.indices((10, 10)).reshape(2, -1).T+5
    obs = np.column_stack((np.tile(xy, (5, 1)), np.repeat(np.arange(-4, 1), 15)))
    angles = np.arange(24)*np.pi/24
    space = (obs[:, None, :2]-patch)@np.stack((np.cos(angles), np.sin(angles)))
    _, precision, det = dispersion._maps()
    means, modes, omega, decay = [], [], [], []
    for law, p in zip(dispersion.LAWS, precision):
        width, speed, rho, noise = law
        k = dispersion._cov(obs, obs, law)+noise*np.eye(len(obs))
        u = np.linalg.solve(k, np.ones(len(obs)))
        means.append(u/u.sum())
        radius = width*np.sqrt(-2*np.log((np.arange(9)+.5)/9))
        frequency = speed*radius
        # At lead h, Re[(R+iI) exp(i omega h)] gives cos((h-t) omega).
        waves = np.stack([np.cos(r*space).mean(2) for r in radius], 1)/len(radius)
        phase = -obs[:, 2:]*frequency
        gain = rho**(-obs[:, 2:])
        kernel = (waves[:, None]*gain[:, None, :, None]*
                  np.stack((np.cos(phase), np.sin(phase)), 1)[..., None])
        modes.append(p@kernel.reshape(75, -1))
        omega.append(frequency)
        decay.append(np.log(rho))
    values = dict(phase_map=np.concatenate(modes, 1), mean_map=np.stack(means, 1),
                  precision=precision.transpose(1, 0, 2).reshape(75, -1), det=det,
                  omega=np.array(omega)[None, :, :, None],
                  decay=np.array(decay)[None, :, None])
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in values.items()}


def _bag(x):
    # Canonicalize the four previous frames by distance to the fixed latest
    # reading. Average exact ties so input order never breaks a tie.
    past = x[:, :4]
    d = (past-x[:, 4:]).square().mean(2)
    order = d.sort(1, descending=True).values
    group = (order[:, :, None] == d[:, None]).to(x.dtype)
    sorted_past = (group@past)/group.sum(2, keepdim=True).clamp_min(1.)
    return torch.cat((sorted_past, x[:, 4:]), 1)


class _Phase(nn.Module):
    def __init__(self, arm, mask):
        super().__init__()
        mask = torch.as_tensor(mask, device="cpu")
        if mask.dtype != torch.bool or not torch.equal(mask, torch.as_tensor(panel.MASK)):
            raise ValueError("dispersion maps require the fixed evolve.panel.MASK")
        ids, lift, _ = _geometry(mask)
        self.register_buffer("ids", ids)
        self.register_buffer("center", lift.view(15, 20, 20)[:, 5:15, 5:15].reshape(15, 100))
        for name, buf in _basis().items():
            self.register_buffer(name, buf.clone())
        self.bag = arm == "Bag"
        self.encoder = nn.Sequential(
            nn.Conv2d(44, 48, 1), nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=2, dilation=2), nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.GELU())
        self.global_context = nn.Sequential(nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 48))
        self.head = nn.Conv2d(48, 40, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (5, 20, 20) or x.dtype != torch.float32:
            raise ValueError("expected FP32 [B,5,20,20] fields")
        obs = x.flatten(2).index_select(2, self.ids)
        if self.bag:
            obs = _bag(obs)
        # Constant shifts pass through the intercept only.
        shift = obs[:, -1].mean(1, keepdim=True)
        obs = obs-shift[:, :, None]
        z = obs.flatten(1)
        r, i = (z@self.phase_map).view(len(z), 8, 2, 9, 100).unbind(2)
        mean = (z@self.mean_map).unsqueeze(2)
        energy = ((z@self.precision).view(len(z), 8, 75)*z[:, None]).sum(2)/74.
        logits = -.175*(self.det+74.*energy.clamp_min(1.e-10).log())
        weights = logits.softmax(1).unsqueeze(2).expand(-1, -1, 100)

        # Quadratic features preserve sign reversal. Cross products retain
        # signed relative phase and the change in successive increments.
        a, b = r.sum(2), i.sum(2)
        power = (r.square()+i.square()).sum(2)
        history = obs[:, -3:]@self.center
        d = history[:, 2:]-history[:, 1:2]
        dd = d-(history[:, 1:2]-history[:, :1])
        context = torch.cat((a.square(), b.square(), a*b, power, weights,
                             d.square(), dd.square(), d*dd, history[:, 2:]*d), 1)
        h = self.encoder(context.asinh().view(len(z), 44, 10, 10))
        h = h+self.global_context(h.mean((2, 3)))[:, :, None, None]
        speed, chirp, decay, amp, mix = self.head(h).flatten(2).tanh().chunk(5, 1)
        # A positive frequency multiplier and a contraction for each mode.
        # Across steps the multiplier changes by up to 0.40 (linear chirp).
        keep = (self.decay*(1.+.8*decay)).exp().unsqueeze(2)
        post = (logits[:, :, None]+2.*mix).softmax(1)
        out = []
        for t in (-.5, .5):
            angle = self.omega*(1.+.45*speed+.40*t*chirp).unsqueeze(2)
            c, s = keep*angle.cos(), keep*angle.sin()
            r, i = c*r-s*i, s*r+c*i
            field = mean+(1.+.45*amp)*r.sum(2)
            out.append(shift+(post*field).sum(1))
        return torch.stack(out, 1)


def build(arm, mask):
    if arm not in ARMS:
        raise ValueError("unknown phase arm "+str(arm))
    return _Phase(arm, mask)
