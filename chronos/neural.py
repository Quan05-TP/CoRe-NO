"""Single-frame and time-series controls for fixed exterior measurements.

All networks see only readings from the prescribed sensor locations. A
precomputed linear Dirichlet extension converts each frame to a grid for
the convolutional and Fourier models. The MLP works on the original readings.
For like-for-like response channels every network learns a correction to
last-frame harmonic continuation. Call build(..., skip=False) when the
response uses another quantity and the physical skip is inappropriate.
"""
import torch
from torch import nn
from torch.nn import functional as F

from ident.neural import _LocalBlock, _Spectral, _coordinates


ARMS = ("FNO", "UNet", "ConvGRU", "MLP")


def _geometry(mask):
    mask = torch.as_tensor(mask, device="cpu")
    if mask.shape != (20, 20) or mask.dtype != torch.bool or not mask.any() or mask[5:15, 5:15].any():
        raise ValueError("expected nonempty exterior-only 20 by 20 boolean mask")
    ids = mask.flatten().nonzero().flatten()
    free = (~mask).flatten().nonzero().flatten()
    all_ids = torch.arange(400)
    xy = torch.stack((all_ids // 20, all_ids % 20), dim=1)
    adj = ((xy[:, None]-xy[None]).abs().sum(-1) == 1).double()
    lap = adj.sum(1).diag()-adj
    transfer = torch.zeros((400, len(ids)), dtype=torch.float64)
    transfer[ids] = torch.eye(len(ids), dtype=torch.float64)
    transfer[free] = torch.linalg.solve(lap[free][:, free], adj[free][:, ids])
    static = torch.cat((_coordinates(20), mask.float()[None, None]), dim=1)
    return ids, transfer.T.float().contiguous(), static


def _center(z):
    return z[:, 5:15, 5:15].flatten(1)


class _MLP(nn.Module):
    def __init__(self, size):
        super().__init__()
        width = 256
        while (size+100+3+2*width)*width+100 > 220000:
            width -= 8
        self.stem = nn.Linear(size, width)
        self.blocks = nn.ModuleList(nn.Linear(width, width) for _ in range(2))
        self.head = nn.Linear(width, 100)

    def forward(self, measured):
        z = self.stem(measured.flatten(1))
        for layer in self.blocks:
            z = z+F.gelu(layer(z))
        return self.head(z)


class _FNO(nn.Module):
    def __init__(self, frames):
        super().__init__()
        self.stem = nn.Conv2d(frames+3, 16, 1)
        self.spectral = nn.ModuleList(_Spectral(16, 7) for _ in range(4))
        self.local = nn.ModuleList(nn.Conv2d(16, 16, 1) for _ in range(4))
        self.head = nn.Sequential(nn.Conv2d(16, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1))

    def forward(self, fields, static):
        z = self.stem(torch.cat((fields, static), dim=1))
        z = F.pad(z, (2, 2, 2, 2))
        for spectrum, conv in zip(self.spectral, self.local):
            z = z+.5*F.gelu(spectrum(z)+conv(z))
        return self.head(z[:, :, 2:22, 2:22])[:, 0]


class _UNet(nn.Module):
    def __init__(self, frames):
        super().__init__()
        self.low = _LocalBlock(frames+3, 20)
        self.mid = _LocalBlock(20, 40)
        self.down = _LocalBlock(40, 80)
        self.up2 = nn.Conv2d(80, 40, 1)
        self.up1 = nn.Conv2d(40, 20, 1)
        self.dec2 = _LocalBlock(80, 40)
        self.dec1 = _LocalBlock(40, 20)
        self.head = nn.Conv2d(20, 1, 1)

    @staticmethod
    def _join(low, skip):
        z = F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((z, skip), 1)

    def forward(self, fields, static):
        a = self.low(torch.cat((fields, static), 1))
        b = self.mid(F.max_pool2d(a, 2))
        z = self.down(F.max_pool2d(b, 2))
        z = self.dec2(self._join(self.up2(z), b))
        return self.head(self.dec1(self._join(self.up1(z), a)))[:, 0]


class _ConvGRU(nn.Module):
    """Shared recurrent cell followed by a dilated local decoder."""
    def __init__(self, frames):
        super().__init__()
        self.frames = frames
        self.gates = nn.Conv2d(52, 96, 3, padding=1)
        self.proposal = nn.Conv2d(52, 48, 3, padding=1)
        self.head = nn.Sequential(nn.Conv2d(48, 48, 3, dilation=2, padding=2),
                                  nn.GELU(), nn.Conv2d(48, 48, 3, dilation=4, padding=4),
                                  nn.GELU(), nn.Conv2d(48, 1, 1))

    def forward(self, fields, static):
        h = fields.new_zeros(len(fields), 48, 20, 20)
        for i in range(self.frames):
            in_t = torch.cat((fields[:, i:i+1], static), 1)
            reset, update = self.gates(torch.cat((in_t, h), 1)).sigmoid().chunk(2, 1)
            proposal = self.proposal(torch.cat((in_t, reset*h), 1)).tanh()
            h = torch.lerp(h, proposal, update)
        return self.head(h)[:, 0]


class _Predictor(nn.Module):
    def __init__(self, arm, frames, mask, skip):
        super().__init__()
        self.frames = frames
        self.dense = arm == "MLP"
        ids, lift, static = _geometry(mask)
        self.register_buffer("ids", ids)
        self.register_buffer("lift", lift)
        self.register_buffer("static", static)
        self.register_buffer("skip", torch.tensor(float(skip)))
        if self.dense:
            self.body = _MLP(frames*len(ids))
        else:
            self.body = {"FNO": _FNO, "UNet": _UNet, "ConvGRU": _ConvGRU}[arm](frames)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (self.frames, 20, 20) or x.dtype != torch.float32:
            raise ValueError("expected float32 observations [N, T, 20, 20]")
        # Fixed-index reads keep hidden values out even if they are NaN.
        measured = x.flatten(2).index_select(2, self.ids)
        fields = (measured@self.lift).view(len(x), self.frames, 20, 20)
        if self.dense:
            correction = self.body(measured)
        else:
            correction = _center(self.body(fields, self.static.expand(len(x), -1, -1, -1)))
        return correction + self.skip*_center(fields[:, -1])


def build(arm, T, mask, *, skip=True):
    """Return a CPU FP32 model. Move it to the training device before use."""
    if arm not in ARMS or type(T) is not int or T not in (1, 3) or type(skip) is not bool:
        raise ValueError("expected a known arm, T in {1, 3} and boolean skip")
    return _Predictor(arm, T, mask, skip)
