"""Five exterior observations to two future central fields.

Wave and Set share the entire coefficient network and the same two-step
recurrence. Their only difference is the five observation features formed
at each sensor. No system labels, times in physical units, target statistics
or batch-dependent normalization are used.
"""
import torch
from torch import nn
from torch.nn import functional as F

from chronos.neural import _geometry
from ident.neural import _LocalBlock, _Spectral


ARMS = ("Wave", "Set", "FNO", "UNet", "ConvGRU")


def _features(readings, ordered):
    """Form features before spatial interpolation to isolate bad readings."""
    now = readings[:, -1:]
    if ordered:
        delta = readings[:, 1:] - readings[:, :-1]
        # Bounded signed increments, in units of the observation RMS.
        # One corrupt historical reading affects at most two increments.
        return torch.cat((now, 1.5*torch.tanh(delta/1.5)), dim=1)
    previous = readings[:, :-1]
    mean = previous.mean(1, keepdim=True)
    variance = (previous-mean).square().mean(1, keepdim=True)
    contrast = 1.5*torch.tanh((now-mean)/1.5)
    return torch.cat((now, mean, torch.log1p(variance), contrast,
                      contrast/(1.+variance)), dim=1)


class _Generator(nn.Module):
    """Infer a frozen, spatially varying damped generator for this trace.

    At each cell the restoring force points toward a convex combination of
    four current neighbors and a learned equilibrium. Directional asymmetry
    allows drift. The initial velocity uses a signed trend plus a learned
    correction. Both steps share all coefficients. A bounded velocity limits
    each update to three normalized units, even with asymmetric transport.
    This gives a finite-horizon increment bound, not long-run stability.
    """
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(8, 48, 3, padding=1)
        self.spatial = nn.ModuleList(nn.Conv2d(48, 48, 3, dilation=d, padding=d)
                                     for d in (1, 2, 4))
        self.global_state = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 96))
        self.head = nn.Sequential(nn.Conv2d(48, 24, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(24, 10, 1))

    def forward(self, fields, static):
        z = F.gelu(self.stem(torch.cat((fields, static), 1)))
        for layer in self.spatial:
            z = z + .5*F.gelu(layer(z))
        gain, bias = self.global_state(z.mean((2, 3))).unsqueeze(-1).unsqueeze(-1).chunk(2, 1)
        out = self.head(z*(1.+gain.tanh())+bias)
        now = fields[:, :1]
        # Last feature is the latest signed increment for Wave or the
        # variance-weighted snapshot contrast for the unordered control.
        q = now + 2.*torch.tanh(out[:, :1])
        v = 2.*torch.tanh(out[:, 1:2]+.25*fields[:, -1:])
        equilibrium = now + 2.*torch.tanh(out[:, 2:3])
        damping, stiffness = out[:, 3:5].sigmoid().chunk(2, 1)
        weights = out[:, 5:].softmax(1)
        states = []
        for _ in range(2):
            p = F.pad(q, (1, 1, 1, 1), mode="replicate")
            neighbors = torch.cat((p[:, :, :-2, 1:-1], p[:, :, 2:, 1:-1],
                                   p[:, :, 1:-1, :-2], p[:, :, 1:-1, 2:], equilibrium), 1)
            restore = (weights*neighbors).sum(1, keepdim=True) - q
            v = 3.*torch.tanh((.9*damping*v + stiffness*restore)/3.)
            q = q+v
            states.append(q)
        return torch.cat(states, 1)


class _FNO(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(8, 16, 1)
        self.spectral = nn.ModuleList(_Spectral(16, 5) for _ in range(3))
        self.local = nn.ModuleList(nn.Conv2d(16, 16, 1) for _ in range(3))
        self.head = nn.Sequential(nn.Conv2d(16, 48, 1), nn.GELU(), nn.Conv2d(48, 2, 1))

    def forward(self, fields, static):
        z = F.pad(self.stem(torch.cat((fields, static), 1)), (2, 2, 2, 2))
        for spectrum, conv in zip(self.spectral, self.local):
            z = z+.5*F.gelu(spectrum(z)+conv(z))
        return fields[:, -1:] + self.head(z[:, :, 2:22, 2:22])


class _UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = _LocalBlock(8, 12)
        self.mid = _LocalBlock(12, 24)
        self.down = _LocalBlock(24, 56)
        self.up2 = nn.Conv2d(56, 24, 1)
        self.up1 = nn.Conv2d(24, 12, 1)
        self.dec2 = _LocalBlock(48, 24)
        self.dec1 = _LocalBlock(24, 12)
        self.head = nn.Conv2d(12, 2, 1)

    @staticmethod
    def _join(low, skip):
        z = F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((z, skip), 1)

    def forward(self, fields, static):
        a = self.low(torch.cat((fields, static), 1))
        b = self.mid(F.max_pool2d(a, 2))
        z = self.down(F.max_pool2d(b, 2))
        z = self.dec2(self._join(self.up2(z), b))
        return fields[:, -1:] + self.head(self.dec1(self._join(self.up1(z), a)))


class _ConvGRU(nn.Module):
    """Reset-after ConvGRU with all five input projections computed together."""
    def __init__(self):
        super().__init__()
        self.inputs = nn.Conv2d(4, 96, 3, padding=1)
        self.recurrent = nn.Conv2d(32, 96, 3, padding=1)
        self.head = nn.Sequential(nn.Conv2d(32, 56, 3, dilation=2, padding=2),
                                  nn.GELU(), nn.Conv2d(56, 56, 3, dilation=4, padding=4),
                                  nn.GELU(), nn.Conv2d(56, 2, 1))

    def forward(self, fields, static):
        h = fields.new_zeros(len(fields), 32, 20, 20)
        frames = torch.cat((fields.transpose(0, 1).unsqueeze(2),
                            static.unsqueeze(0).expand(5, -1, -1, -1, -1)), dim=2)
        for frame in self.inputs(frames.flatten(0, 1)).chunk(5, 0):
            xg, xp = frame.split((64, 32), dim=1)
            hg, hp = self.recurrent(h).split((64, 32), dim=1)
            reset, update = (xg+hg).sigmoid().chunk(2, 1)
            proposal = (xp+reset*hp).tanh()
            h = torch.lerp(h, proposal, update)
        return fields[:, -1:] + self.head(h)


class _Predictor(nn.Module):
    def __init__(self, arm, mask):
        super().__init__()
        ids, lift, static = _geometry(mask)
        if len(ids) != 15:
            raise ValueError("expected exactly 15 exterior sensors")
        self.register_buffer("ids", ids)
        self.register_buffer("lift", lift)
        self.register_buffer("static", static)
        self.arm = arm
        self.body = {"Wave": _Generator, "Set": _Generator, "FNO": _FNO,
                     "UNet": _UNet, "ConvGRU": _ConvGRU}[arm]()

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (5, 20, 20) or x.dtype != torch.float32:
            raise ValueError("expected float32 observations [B,5,20,20]")
        readings = x.flatten(2).index_select(2, self.ids)
        if self.arm in ("Wave", "Set"):
            readings = _features(readings, self.arm == "Wave")
        fields = (readings@self.lift).view(len(x), 5, 20, 20)
        y = self.body(fields, self.static.expand(len(x), -1, -1, -1))
        return y[:, :, 5:15, 5:15].flatten(2)


def build(arm, mask):
    """Build a CPU FP32 module. Move it once before graph capture."""
    if arm not in ARMS:
        raise ValueError("unknown arm "+str(arm))
    return _Predictor(arm, mask)
