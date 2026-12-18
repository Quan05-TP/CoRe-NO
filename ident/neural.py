"""Shared neural baselines for the three-channel spatial-gap protocol.

Input planes are the externally standardized masked field, observation
mask and exterior confidence. Every arm returns an unconstrained scalar
field. The caller chooses the supervised subset and the common loss.
No target values, sample identifiers or system-dependent settings enter here.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("UNet", "FNO", "DeepONet", "MLP")


def _coordinates(side):
    t = torch.linspace(-1., 1., side)
    return torch.stack(torch.meshgrid(t, t, indexing="ij"), dim=0).unsqueeze(0)


class _FieldModel(nn.Module):
    def __init__(self, side):
        super().__init__()
        self.side = side

    def check(self, x):
        if x.ndim != 4 or x.shape[1:] != (3, self.side, self.side):
            raise ValueError("expected [batch, 3, side, side] public inputs")


class _LocalBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(4, cout), nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(4, cout), nn.GELU(),
        )


class UNet(_FieldModel):
    """Two-scale encoder-decoder with lateral skips and bilinear upsampling."""
    def __init__(self, side):
        super().__init__(side)
        self.register_buffer("grid", _coordinates(side))
        self.encoder1 = _LocalBlock(5, 20)
        self.encoder2 = _LocalBlock(20, 40)
        self.bottleneck = _LocalBlock(40, 80)
        self.up2 = nn.Conv2d(80, 40, 1)
        self.up1 = nn.Conv2d(40, 20, 1)
        self.decoder2 = _LocalBlock(80, 40)
        self.decoder1 = _LocalBlock(40, 20)
        self.head = nn.Conv2d(20, 1, 1)

    @staticmethod
    def join(x, skip):
        high = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((high, skip), dim=1)

    def forward(self, x):
        self.check(x)
        a = self.encoder1(torch.cat((x, self.grid.expand(len(x), -1, -1, -1)), dim=1))
        b = self.encoder2(F.max_pool2d(a, 2))
        v = self.bottleneck(F.max_pool2d(b, 2))
        v = self.decoder2(self.join(self.up2(v), b))
        return self.head(self.decoder1(self.join(self.up1(v), a)))[:, 0]


class _Spectral(nn.Module):
    """Complex Fourier channel mixing on two disjoint low-frequency bands."""
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        # FP32 pairs keep the real scalar parameter count explicit to AdamW.
        self.weight = nn.Parameter(torch.randn(2*modes, modes, width, width, 2)
                                   / math.sqrt(2.*width))

    def forward(self, x):
        n, c, h, w = x.shape
        k = self.modes
        spectrum = torch.fft.rfft2(x, norm="ortho")
        band = torch.cat((spectrum[:, :, :k, :k], spectrum[:, :, -k:, :k]), dim=2)
        # One batched complex matmul per layer. The first frequency axis
        # contains both signed bands and the second is a real-FFT half axis.
        kernel = torch.view_as_complex(self.weight)
        mixed = torch.einsum("bcij,ijco->boij", band, kernel)
        out = spectrum.new_zeros((n, c, h, w//2+1))
        out[:, :, :k, :k] = mixed[:, :, :k]
        out[:, :, -k:, :k] = mixed[:, :, k:]
        return torch.fft.irfft2(out, s=(h, w), norm="ortho")


class FNO(_FieldModel):
    """Four residual spectral layers and a pointwise decoder."""
    def __init__(self, side):
        super().__init__(side)
        self.register_buffer("grid", _coordinates(side))
        self.pad = max(2, side//5)
        width, modes = 16, min(7, (side+self.pad)//2)
        self.lift = nn.Conv2d(5, width, 1)
        self.nonlocal_layers = nn.ModuleList(_Spectral(width, modes) for _ in range(4))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(4))
        self.head = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1))

    def forward(self, x):
        self.check(x)
        y = self.lift(torch.cat((x, self.grid.expand(len(x), -1, -1, -1)), dim=1))
        y = F.pad(y, (0, self.pad, 0, self.pad))
        for operator, pointwise in zip(self.nonlocal_layers, self.local):
            y = y+.5*F.gelu(operator(y)+pointwise(y))
        return self.head(y[:, :, :self.side, :self.side])[:, 0]


class DeepONet(_FieldModel):
    """Branch coefficients times a coordinate-only trunk evaluated once per grid."""
    def __init__(self, side):
        super().__init__(side)
        self.rank = 96
        xy = _coordinates(side)[0].flatten(1).T.contiguous()
        freq = math.pi*torch.tensor([1., 2., 4., 8.])
        phase = (xy[:, :, None]*freq).flatten(1)
        self.register_buffer("positions", torch.cat((xy, phase.sin(), phase.cos()), dim=1))
        self.branch = nn.Sequential(
            nn.Linear(3*side*side, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, self.rank))
        self.trunk = nn.Sequential(
            nn.Linear(self.positions.shape[1], 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, self.rank))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        self.check(x)
        field = self.branch(x.flatten(1)) @ self.trunk(self.positions).T
        return field.reshape(len(x), self.side, self.side)+self.bias


class MLP(_FieldModel):
    """Dense input-to-field map with two hidden residual layers."""
    def __init__(self, side):
        super().__init__(side)
        self.input = nn.Linear(3*side*side, 128)
        self.hidden = nn.ModuleList(nn.Linear(128, 128) for _ in range(2))
        self.output = nn.Linear(128, side*side)

    def forward(self, x):
        self.check(x)
        y = self.input(x.flatten(1))
        for layer in self.hidden:
            y = y+F.gelu(layer(y))
        return self.output(y).reshape(len(x), self.side, self.side)


def build(arm, side=20):
    """Create one FP32 model. Move the returned module to the training device."""
    if not isinstance(side, int) or side < 8:
        raise ValueError("side must be an integer of at least 8")
    if arm not in ARMS:
        raise ValueError("unknown neural arm")
    return {"UNet": UNet, "FNO": FNO, "DeepONet": DeepONet, "MLP": MLP}[arm](side)
