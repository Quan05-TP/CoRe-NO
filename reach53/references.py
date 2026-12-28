"""Common-information adaptations of sparse sensing and operator baselines.

All methods decode the same three signed increments. No interior input or
supervision beyond the central patch. References and differences in METHODS.md.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .frames import Reader

NAMES = ("SHRED", "Senseiver", "Position", "MaskedFNO", "FLRONet")


def bundle(p, packet, valid):
    z, m, code, t, scale = p(packet, valid)
    xy = p.xy.index_select(0, code)
    delta = torch.cat([z[:, :1]*0., z[:, 5:]], dim=1)
    return z[:, :5], delta, xy, m, t, scale


class SHRED(Reader):
    """Two recurrent cells with a shallow fully connected decoder."""
    def __init__(self, d=192):
        super().__init__()
        self.cell = nn.LSTMCell(129, d)
        self.next = nn.LSTMCell(d, d)
        self.decode = nn.Sequential(nn.Linear(d, 384), nn.LayerNorm(384), nn.ReLU(),
                                    nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 48))
        self.width = d

    def estimate(self, packet, valid=None):
        x, dx, xy, m, t, gain = bundle(self.public, packet, valid)
        hidden = x.new_zeros(len(x), self.width)
        a = b = (hidden, hidden)
        loc = xy.flatten(1)/16.
        for j in range(5):
            inp = torch.cat([x[:, j], dx[:, j], m[:, j], loc, t], 1)
            def advance(old, cell, u):
                v = cell(u, old)
                ok = m[:, j].sum(-1, True) > 0
                return tuple(torch.where(ok, h, h0) for h, h0 in zip(v, old))
            a = advance(a, self.cell, inp)
            b = advance(b, self.next, a[0])
        return self.decode(b[0]).view(-1, 3, 16), gain, None


class Attend(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.heads = heads
        self.v = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d*2, bias=False))
        self.q = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d, bias=False))
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d*2),
                                nn.GELU(), nn.Linear(d*2, d))

    def forward(self, q, x, ok=None):
        def head(a):
            return a.reshape(len(q), a.size(1), self.heads, -1).transpose(1, 2)
        k, v = self.v(x).chunk(2, -1)
        mask = None if ok is None else ok[:, None, None].bool()
        v = F.scaled_dot_product_attention(head(self.q(q)), head(k), head(v), attn_mask=mask)
        q = q + self.proj(v.transpose(1, 2).reshape_as(q))
        return q + self.ff(q)


class Sensors(Reader):
    """One token per sensor with time-ordered history, mask and position."""
    def __init__(self, kind, d=128):
        super().__init__()
        self.kind = kind
        self.register_buffer("w", (math.pi / 18.)*torch.arange(1., 10.), persistent=False)
        self.src = nn.Linear(38+15+4, d)
        self.dst = nn.Linear(38+4, d)
        self.read = Attend(d)
        self.mix = nn.ModuleList([Attend(d) for _ in range(2)])
        self.decode = Attend(d)
        if kind == 'Senseiver':
            self.latents = nn.Parameter(.07 * torch.randn(1, 24, d))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 96), nn.GELU(), nn.Linear(96, 3))

    def embed(self, xy):
        j = (xy[..., None] * self.w).flatten(-2)
        return torch.cat([xy/16., j.sin(), j.cos()], -1)

    def estimate(self, packet, valid=None):
        x, dx, xy, m, t, gain = bundle(self.public, packet, valid)
        n = len(x)
        def tokens(feat):
            return torch.cat((feat, t[:, None].expand(n, feat.size(1), 4)), -1)
        u = self.src(tokens(torch.cat([self.embed(xy), torch.cat((x, dx, m), 1).transpose(1, 2)], 2)))
        q = self.dst(tokens(self.embed(self.public.core)[None].expand(n, -1, -1)))
        start = self.latents.expand(n, -1, -1) if self.kind == 'Senseiver' else q
        h = self.read(start, u, m[:, -1])
        for layer in self.mix:
            h = layer(h, h)
        h = self.decode(q, h) if self.kind == 'Senseiver' else self.decode(h, u, m[:, -1])
        return self.head(h).transpose(1, 2), gain, None


def reference(kind):
    assert kind in NAMES, kind
    if kind == "SHRED":
        return SHRED()
    if kind in ("Position", "Senseiver"):
        return Sensors(kind)
    from .spectral import Field
    return Field(kind)
