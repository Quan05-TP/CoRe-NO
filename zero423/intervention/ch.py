"""Pair-supervised, single-program thermal reconstruction.

Physical assumptions shared by the direct and paired arms: periodic width 2,
unit fluid height, plates of thickness 1/8, unit fluid heat capacity, fixed
boundary temperatures 1 and 0, eight 0.1-time intervals of volumetric power
in strips of thickness 1/32, kappa = Ra**(-1/2). These are benchmark metadata,
not estimated from fluid or held-out data. No solver states are read.

A translation-equivariant state decoder uses the pre-command snapshot. A
linear heat lift evaluates a half-space Green function for each control. Its
learned, bounded gain depends on pre-command state, not on the other member
of a test pair. Both losses evaluate exactly the same graph on the same pairs.
"""
import numpy as np
import torch
from torch import nn


def _families(tr):
    if tr.name != 'train' or tr.task != 'CH':
        raise ValueError('CH training view required')
    if tr.x.shape[1:] != (128, 10) or tr.q.ndim != 2 or tr.y.shape[1:] != (len(tr.q), 1):
        raise ValueError('expected ordered 8 x 2 x 8 commands and fixed probe layout')
    groups, labels, counts = np.unique(tr.groups, return_inverse=True, return_counts=True)
    if len(groups) == 0 or not np.all(counts == 2):
        raise ValueError('each source family needs exactly two interventions')
    ids = np.argsort(labels.reshape(-1), kind='stable').reshape(-1, 2)
    a, b = tr.x[ids[:, 0]], tr.x[ids[:, 1]]
    if not np.array_equal(a[:, :, :8], b[:, :, :8]) or not np.array_equal(a[:, :16, 9], b[:, :16, 9]):
        raise ValueError('matched programs must share a pre-command state')
    if np.any((a[:, :, 8] == b[:, :, 8]).all(axis=1)):
        raise ValueError('identical programs')
    return ids


class sampler:
    """All sparse source sites for each program, with adjacent matched rows."""
    def __init__(self, tr):
        self.pairs = _families(tr)
        self.info = dict(families=len(self.pairs), points_per_program=len(tr.q),
                         unit='same initial state, different strip redistribution',
                         conditioning='first pre-command snapshot and commands')
        self.tr = tr

    def batch(self, rng, batch, device):
        if batch <= 0 or batch % 2:
            raise ValueError('positive even batch required')
        ids = self.pairs[rng.integers(len(self.pairs), size=batch//2)].reshape(-1)
        x = self.tr.observations(ids)
        y = (self.tr.y[ids]-self.tr.ym)/self.tr.ys
        def tensor(v):
            return torch.tensor(v, device=device, dtype=torch.float32)
        return tensor(x), tensor(self.tr.q)[None].expand(batch, -1, -1), None, tensor(y)


class Thermal(nn.Module):
    def __init__(self, tr, width, paired):
        super().__init__()
        ids = _families(tr)
        # Fixed train-only physical scale for the intervention residual.
        delta = (tr.y[ids[:, 0]].astype(float)-tr.y[ids[:, 1]]) / tr.ys
        scale = max(float(np.sqrt(np.mean(delta**2))), 1.e-6)
        for key, value in dict(xm=tr.xm, xs=tr.xs, ym=tr.ym, ys=tr.ys,
                               horizon=(7.5-np.arange(8))*.1, strips=(np.arange(8)+.5)/8,
                               modes=np.arange(1, 4)*2*np.pi, pair_scale=scale).items():
            self.register_buffer(key, torch.as_tensor(value, dtype=torch.float32))
        self.pair_weight = .05*float(paired)

        # Conjugation of the Fourier modes implements lateral reflection.
        # Reflecting vertically swaps plates and negates temperature anomalies.
        self.register_buffer('parity', torch.tensor([1.]*3+[-1.]*3))
        self.decode = nn.Sequential(nn.Linear(14, width), nn.SiLU(), nn.Linear(width, width),
                                    nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                    nn.Linear(width, 2))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    @staticmethod
    def _offset(z):
        # Observations are means over square cells, including the source
        # probes. Dyadic centre coordinates encode cell width independently
        # of query order and chunking. Non-grid queries are point values.
        offset = torch.zeros_like(z)
        for h in (32, 64, 128):
            offset = offset+(z.mul(h).remainder(1.) == .5).to(z.dtype)/h
        return offset/(2.*3.**.5)

    def _lift(self, raw, dist, dx):
        # Method of images at a planar solid-fluid interface. Temperatures
        # propagate across it according to the ratio of thermal effusivities.
        # Lateral spread uses fluid diffusivity and periodic strip distances.
        k = raw[:, None, 0, 4:6, None]
        c = raw[:, None, 0, 6:8, None]
        kap = 10.**(-.5*raw[:, 0, 3])
        length = 2*torch.sqrt(kap[:, None, None, None]*self.horizon)
        shift = self._offset(dist[..., :1])[..., None]
        d = dist[..., None]/length
        h = (1./32)*torch.sqrt(c/k)/length
        eff = (k*c).sqrt()
        # Two-point Gauss-Legendre quadrature along both cell axes.
        a, b = d-shift/length, d+shift/length
        kernel = (.05*eff/((1+eff)*c))*(torch.erf(a+h)-torch.erf(a)+torch.erf(b+h)-torch.erf(b))
        width = length.transpose(-1, -2)
        l, r = dx-shift, dx+shift
        lateral = .25*(torch.erf((l+.125)/width)-torch.erf((l-.125)/width)
                       +torch.erf((r+.125)/width)-torch.erf((r-.125)/width))
        power = raw[:, :, 8].reshape(len(raw), 8, 2, 8)
        local = torch.einsum('bqts,btis->bqit', lateral, power)
        return (kernel*local).sum(-1)

    def parts(self, x, q):
        raw = x*self.xs+self.xm
        # The first 16 measurements precede all commands. Normalizing each
        # plate removes the offset and an unknown material-dependent gain.
        r = x[:, :16, 9].reshape(len(x), 2, 8)
        r = r-r.mean(-1, keepdim=True)
        r = r / r.square().mean(-1, keepdim=True).clamp_min(1.e-15).sqrt()
        dx = (q[..., :1]-self.strips+.5).remainder(1.)-.5
        phase = dx[..., None]*self.modes
        basis = torch.cat((phase.cos(), phase.sin()), -1)
        f = torch.einsum('bqsm,bis->bqim', basis, r)*.5
        # Two directions of vertical reflection for the same query.
        both = torch.stack((f.flatten(2), -f.flip(2).flatten(2)), 2)
        z = q[..., 1:2]
        dist = torch.cat((z, 1-z), -1)
        ra = (raw[:, 0, 3]-6.5)[:, None, None].expand_as(dist)
        coords = torch.stack((2*dist-1, 2*ra), -1)
        reflected = both*self.parity.repeat(2)
        features = torch.cat((torch.stack((both, reflected), -2),
                              coords.unsqueeze(-2).expand(-1, -1, -1, 2, -1)), -1)
        heads = self.decode(features).mean(-2)

        resist = .125/raw[:, None, 0, 4:6]
        slope = 1./(1.+resist.sum(-1, keepdim=True))
        conduction = 1.-slope*(z+resist[..., :1])
        sinz = (torch.pi*z).sin()
        envelope = .22*slope*sinz*(2.-sinz.square())
        state = .5*(heads[:, :, :1, 0]-heads[:, :, 1:, 0])
        background = (conduction+envelope*state-self.ym)/self.ys
        # Near the interface diffusion dominates transport. Bound the
        # extrapolated correction where no source measurements supervise it.
        attenuation = (dist/.078125).clamp(0, 1).square()
        gain = torch.exp(1.2*attenuation*heads[..., 1].tanh())
        response = (self._lift(raw, dist, 2*dx.unsqueeze(-2))*gain).sum(-1, keepdim=True)/self.ys
        return background, response

    def forward(self, x, q, ctx=None):
        base, response = self.parts(x, q)
        return base+response

    def loss(self, x, q, ctx, y):
        base, response = self.parts(x, q)
        field = (base+response-y).square().mean()
        # The shared background cancels exactly for a valid source pair.
        # Subtract before adding it to retain the precision of tiny changes.
        residual = (response[::2]-response[1::2])-(y[::2]-y[1::2])
        pair = (residual/self.pair_scale).square().mean()
        return field+self.pair_weight*pair


def build(tr, width, paired):
    return Thermal(tr, width, paired)
