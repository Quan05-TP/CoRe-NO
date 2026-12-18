"""Apply the previous adaptive separable kernel to the fixed mask protocol."""
from dataclasses import dataclass

import torch

from nextop.kernel import Kernel
from .classical import _layout, _coords


def packet(x, ids, mid):
    xy = (_coords(ids).float()+.5)/20
    features = x.new_zeros(len(x), len(ids), 8)
    features[:, :, :2] = xy
    features[:, :, 2] = x[:, 0].flatten(1)[:, ids]
    q = ((_coords(mid).float()+.5)/20)[None].expand(len(x), -1, -1)
    return dict(x=features, xm=x.new_ones(len(x), len(ids), dtype=torch.bool),
                q=q, w=x.new_ones(len(x), len(mid)), sy=x.new_empty(0))


@dataclass
class Adapter:
    model: Kernel
    ids: torch.Tensor
    mid: torch.Tensor
    mask: torch.Tensor
    params: int

    @torch.no_grad()
    def predict(self, x):
        if not torch.equal(self.mask.expand_as(x[:, 1:]), x[:, 1:]):
            raise ValueError("adaptive query layout changed")
        return self.model(packet(x, self.ids, self.mid))[:, :, 0]


@torch.no_grad()
def fit(x, y):
    ids, mid = _layout(x)
    p = packet(x, ids, mid)
    out = y.new_zeros(len(y), len(mid), 4)
    out[:, :, 0] = y
    model = Kernel(dict(p, y=out, cm=y.new_tensor([[1., 0., 0., 0.]])))
    return Adapter(model, ids, mid, x[0, 1:].clone(), sum(t.numel() for t in model.buffers()))
