"""Supplementary, fully shared spatial controls. See CENSUS_CONTROLS.md."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from .aperture import CORE
from .aperture_reader import normalize
from .horizon_readers import history
from .spectral import Frequencies, SIDE
from .census_fit import train

NAMES = ("MaskedFNO", "FilledFNO", "KernelGraph", "OddGraph")


@lru_cache(None)
def layout():
    indices, xy = history()
    ok = indices.transpose(0, 2, 1) < 75
    live = ok.any(-1)
    assert np.array_equal(live, ok[..., -2:].all(-1))
    assert (ok.sum((1, 2)) == 75).all()
    u = (np.arange(SIDE) - (SIDE - 1)/2) / 16
    loc = np.stack(np.meshgrid(u, u, indexing="ij"), axis=2).reshape(-1, 2)
    target = (np.asarray(CORE) + .5) / 16
    out = np.argmin(np.square(loc[:, None] - target).sum(-1), axis=0)
    assert np.array_equal(loc[out], target)
    d = loc[None, :, None] - xy[:, None]
    dist = np.square(d).sum(-1) + 1.e4 * (~live[:, None])
    nearest = dist.argmin(-1)
    d0 = d[np.arange(len(xy))[:, None], np.arange(len(loc)), nearest]
    occupied = (dist.min(-1) == 0.)
    assert (occupied.sum(1) == live.sum(1)).all()
    def edges(q):
        r = q[:, :, None] - xy[:, None]
        return np.concatenate((r, np.square(r).sum(-1, keepdims=True)), axis=-1)
    return dict(indices=indices.transpose(0, 2, 1), xy=xy, live=live, loc=loc, target=target,
                out=out, nearest=nearest, offsets=d0, occupied=occupied,
                neighborhood=edges(xy), to_center=edges(target[None]))


class Integral(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.kernel = nn.Sequential(nn.Linear(3, 48), nn.SiLU(), nn.Linear(48, width))
        self.inp = nn.Linear(width, width)
        self.residual = nn.Linear(width, width)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width))

    def forward(self, x, state, code, edges, live):
        # One integral per feature channel. The geometry catalogue contains
        # no labels. Weight matrices depend on relative offsets only.
        weight = self.kernel(edges) * live[:, None, :, None]
        mass = live.sum(1).view(-1, 1, 1, 1)
        w = (weight / mass).permute(0, 3, 1, 2).contiguous().index_select(0, code)
        message = (w @ self.inp(x).transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)
        return state + self.out(message + self.residual(state))


class Spatial(nn.Module):
    def __init__(self, name):
        super().__init__()
        assert name in NAMES
        self.name = name
        self.grid = name.endswith("FNO")
        for k, v in layout().items():
            if self.grid and k in ("neighborhood", "to_center"):
                continue
            dtype = torch.long if v.dtype.kind == "i" else torch.float32
            self.register_buffer(k, torch.as_tensor(v, dtype=dtype).contiguous(), persistent=False)
        if self.grid:
            width = 16
            self.embed = nn.Linear(25, width)
            self.body = nn.Sequential(*[Frequencies(width, 6) for _ in range(3)])
        else:
            width = 48
            self.embed = nn.Linear(22, width)
            self.query = nn.Linear(4, width)
            self.body = nn.ModuleList([Integral(width) for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 1))

    def tokens(self, p):
        x, s = normalize(p[:, :75])
        code = p[:, 75].long()
        addr = self.indices.index_select(0, code)
        ok = (addr != 75).float()
        z = torch.nn.functional.pad(x, (0, 1)).gather(1, addr.flatten(1)).view_as(ok)
        consecutive = ok[..., 1:] * ok[..., :-1]
        d = z.diff(dim=2) * consecutive
        v = (d.square().sum((1, 2)) / consecutive.sum((1, 2)) + .002**2).sqrt()[:, None]
        signal = torch.cat((z, d / v[:, None]), dim=-1)
        mask = torch.cat((ok, consecutive), dim=-1)
        t = torch.cat((v, p[:, -1:]), dim=1).log() * .25
        return signal, mask, code, t, s*v

    def fourier(self, z, code, t):
        b = len(z)
        addr = self.nearest.index_select(0, code)
        occupied = self.occupied.index_select(0, code)[..., None]
        data = z.gather(1, addr[..., None].expand(-1, -1, z.shape[-1]))
        delta = self.offsets.index_select(0, code)
        if self.name == "MaskedFNO":
            delta = delta * 0.
            data = data * occupied
        side = SIDE * SIDE
        w = torch.cat((data, self.loc.expand(b, -1, -1), t[:, None].expand(-1, side, -1),
                       occupied, delta), dim=-1)
        field = self.body(self.embed(w).view(b, SIDE, SIDE, -1))
        return self.head(field.flatten(1, 2).index_select(1, self.out)).squeeze(-1)

    def graph(self, z, code, t):
        at = self.xy.index_select(0, code)
        x = self.embed(torch.cat((z, at, t[:, None].expand(-1, at.shape[1], -1)), dim=2))
        q = self.query(torch.cat((self.target.expand(len(x), -1, -1),
                                  t[:, None].expand(-1, len(self.target), -1)), dim=2))
        for layer in self.body[:2]:
            x = layer(x, x, code, self.neighborhood, self.live)
        return self.head(self.body[-1](x, q, code, self.to_center, self.live)).squeeze(-1)

    def estimate(self, p):
        s, m, code, t, unit = self.tokens(p)
        z = torch.cat((s, m), -1)
        if self.grid:
            value = self.fourier(z, code, t)
        elif self.name == "OddGraph":
            y = self.graph(torch.cat((z, torch.cat((-s, m), -1)), 0),
                           code.repeat(2), t.repeat(2, 1))
            a, b = y.chunk(2)
            value = .5 * (a - b)
        else:
            value = self.graph(z, code, t)
        return value, unit

    def forward(self, p):
        a, b = self.estimate(p)
        return a*b


if __name__ == "__main__":
    train(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), NAMES, Spatial, prior="orders55a")
