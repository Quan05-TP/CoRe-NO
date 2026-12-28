"""Grid baselines using real 2-D Fourier layers, no interior labels on the grid."""
import math
import numpy as np
import torch
from torch import nn
from .frames import Reader, geometry
from .references import bundle

SIDE = 36


class Frequencies(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(2*modes, modes, width, width, 2) * (.5/width)**.5)
        self.modes = modes
        self.skip = nn.Linear(width, width)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.GELU())

    def forward(self, x):
        b, h, w, c = x.shape
        k = self.modes
        z = torch.fft.rfft2(x.permute(0, 3, 1, 2).contiguous(), norm="ortho")
        part = torch.cat([z[:, :, :k, :k], z[:, :, -k:, :k]], 2)
        # Explicit complex channel mixing on positive and negative rows.
        u = torch.einsum("bchw,hwcd->bdhw", part, torch.view_as_complex(self.weight))
        a = torch.nn.functional.pad(u[:, :, :k], (0, w//2+1-k, 0, h-2*k))
        e = torch.nn.functional.pad(u[:, :, k:], (0, w//2+1-k))
        y = torch.fft.irfft2(torch.cat([a, e], 2), s=(h, w), norm="ortho")
        return self.out(self.skip(x)+y.permute(0, 2, 3, 1))


class Field(Reader):
    def __init__(self, kind, width=None, modes=7):
        super().__init__()
        assert kind in ('MaskedFNO', 'FLRONet')
        self.kind = kind
        width = width or (24 if kind == 'MaskedFNO' else 16)
        g = geometry()
        coord = np.arange(SIDE) - (SIDE - 1)/2
        loc = np.stack(np.meshgrid(coord, coord, indexing='ij'), -1).reshape(-1, 2)
        index = lambda q: ((q + (SIDE-1)/2) @ np.array([SIDE, 1])).astype('int64')
        good = (g["order"][:, -1] != 75)
        indices = index(g['xy'])
        indices[~good] = SIDE*SIDE
        for k, v in dict(loc=loc.astype('f'), maskpos=indices, corepos=index(g['core'])).items():
            self.register_buffer(k, torch.as_tensor(v), persistent=False)
        chan = 21 if kind == "MaskedFNO" else 7
        self.embed = nn.Linear(chan, width)
        self.layers = nn.Sequential(*(Frequencies(width, modes) for _ in range(3)))
        self.output = nn.Sequential(nn.Linear(width, 80), nn.GELU(),
                                    nn.Linear(80, 3 if kind == 'MaskedFNO' else 32))
        if kind == "FLRONet":
            # The trunk sees actual relative times and native lead.
            self.trunk = nn.Sequential(nn.Linear(27, 96), nn.GELU(), nn.Linear(96, 96),
                                       nn.GELU(), nn.Linear(96, 32))
            self.register_buffer("hist", torch.arange(-4., 1.), persistent=False)
            self.register_buffer("lead", torch.arange(3.), persistent=False)
            self.register_buffer("freq", torch.logspace(-1, 1.5, 10), persistent=False)

    def grid(self, x, code):
        b, h, _ = x.shape
        index = self.maskpos.index_select(0, code)
        a = x.new_zeros(b, h, SIDE*SIDE+1)
        a.scatter_add_(2, index[:, None].expand_as(x), x)
        return a[:, :, :-1].transpose(1, 2)

    def read(self, x):
        z = self.layers(self.embed(x).reshape(len(x), SIDE, SIDE, -1))
        return self.output(z.flatten(1, 2).index_select(1, self.corepos))

    def estimate(self, packet, valid=None):
        x, dx, xy, m, t, scale = bundle(self.public, packet, valid)
        b = len(x)
        code = packet[:, 75].long()
        if self.kind == 'MaskedFNO':
            v = self.grid(torch.cat([x, dx, m], 1), code)
            field = torch.cat([v, self.loc[None].expand(b, -1, -1)/18.,
                               t[:, None].expand(-1, SIDE*SIDE, -1)], -1)
            return self.read(field).transpose(1, 2), scale, None
        # Build a Voronoi extension with occupancy, relative offset and
        # positions. Query on the 4 x 4 core only after spatial propagation.
        diff = self.loc[None, :, None]-xy[:, None]
        invalid = (m[:, -1] == 0.)
        dist = diff.square().sum(3) + invalid[:, None].float()*1.e5
        idx = dist.argmin(2)
        offset = self.loc[None]-xy.gather(1, idx[..., None].expand(-1, -1, 2))
        idx = idx[:, None].expand(-1, 5, -1)
        occupied = self.grid(m, code).transpose(1, 2)
        coord = torch.cat([offset/18., self.loc[None].expand(b, -1, -1)/18.], -1)
        a = torch.stack([x.gather(2, idx), dx.gather(2, idx), occupied], -1)
        field = torch.cat([a, coord[:, None].expand(-1, 5, -1, -1)], -1)
        value = self.read(field.flatten(0, 1)).reshape(b, 5, 16, -1)
        dt = packet[:, 76:77, None]
        tau = (t[:, 1:2, None]+1.) * self.hist[None, None]
        tq = self.lead[None, :, None].expand(b, -1, 5)
        if packet.shape[1]==84:
            # Intervals are dimensionless multiples of the per-window
            # native clock. The last observed tick is the time origin.
            dticks=packet[:,77:81]*(t[:,1:2]+1.)
            tau=torch.cat([-dticks.flip(1).cumsum(1).flip(1),dticks[:,:1]*0.],1)[:,None]
            leads=packet[:,82:84]
            tq=torch.cat([leads[:,:1]*0.,leads.cumsum(1)],1)[:,:,None].expand(-1,-1,5)
        delta = tq - tau
        theta = (delta * dt)[..., None] * self.freq
        features = torch.cat([theta.cos(), theta.sin(), delta[..., None]/8.,
                              tq[..., None]/2., tau.expand_as(tq)[..., None]/8.,
                              t[:, None, None].expand(-1, 3, 5, -1)], -1)
        weights = self.trunk(features) * m.amax(-1)[:, None, :, None]
        y = torch.einsum('bftc,btpc->bfp', weights, value)
        return y, scale, None
