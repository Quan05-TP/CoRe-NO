"""Atlas config B comparators, restricted to the NextOp external-only packet.

Use the same training objects as runner.Fit. Atlas's graph operators transform
raw x internally. Its historical fits additionally need physical training
labels to construct their fixed bases and normalization buffers. All of these
buffers live in the returned module and are included in its state_dict.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from atlas import baselines

EXPERTS = {task: baselines.EXPERTS[task] for task in ('AR', 'CY', 'HX', 'LDC', 'PO', 'EL')}
_TASK = {name: task for task, names in EXPERTS.items() for name in names}
_HISTORICAL = {'AR': (240, 4), 'HX': (100, 4), 'LDC': (90, 3)}
_PUBLIC = frozenset('x xm q w sx sy mask ctx cm tm ymean ystd smean sstd'.split())


def _check(d):
    if d.keys() != _PUBLIC or any(d[k].numel() for k in ('sx', 'sy', 'mask')):
        raise ValueError('Only the external-only packet without labels or sensors is allowed')
    n = len(d['x'])
    if any(not torch.is_tensor(t) or not t.ndim or t.shape[0] != n for t in d.values()):
        raise ValueError('Every cached tensor needs an object axis')


def _rows(train, task):
    """Undo packing only for supervised source cases. Never inspect a target."""
    length, channels = _HISTORICAL[task]
    x, xm, q, w, cm, y, mu, sd = (
        train[k].detach().cpu().numpy()
        for k in ('x', 'xm', 'q', 'w', 'cm', 'y', 'ymean', 'ystd'))
    if (x.shape[1:] != (length, 8) or not xm.all() or not (w > 0).all()
            or not (cm == (np.arange(4) < channels)).all()):
        raise ValueError(f'{task} requires the fixed unpadded source layout')
    if task == 'AR' and np.any(x[..., 7]):
        raise ValueError('Pressure flags must be absent from the external airfoil geometry')
    mu, sd = mu[:, None, :channels], sd[:, None, :channels]
    phys = y[..., :channels] * sd + mu
    if task == 'HX':
        # fixed._Grid detects no-slip training anchors by exact zero velocity.
        # pack() used float64 moments subsequently rounded to float32. Undo
        # only this roundoff on the same radius across all cases/velocities.
        tol = 4 * np.finfo(np.float32).eps * (np.abs(mu[..., 1:4]) + sd[..., 1:4])
        zero = np.all(np.abs(phys[..., 1:4]) <= tol, axis=(0, 2))
        wall = np.abs(np.linalg.norm(q[0] - .5, axis=1) - .5) < .003
        phys[:, wall & zero, 1:] = 0.
    return [dict(x=a, q=b, y=c) for a, b, c in zip(x, q, phys)]


class Expert(nn.Module):
    def __init__(self, train, arm):
        super().__init__()
        if arm not in _TASK:
            raise ValueError(f'Unknown specialist {arm}')
        task = _TASK[arm]
        self.encode({k: v for k, v in train.items() if k != 'y'})
        rows = _rows(train, task) if task in _HISTORICAL else None
        self.model = baselines.build(arm, task, config='B', train=rows)

    def encode(self, d):
        _check(d)
        if torch.any(d['ctx']) or torch.any(d['tm']):
            raise ValueError('No support set or internal sensor channels allowed')
        return dict(d)

    def forward(self, encoded):
        _check(encoded)
        # Empty sx/sy select the native zero pressure update on AR and skip
        # the history GRU on CY. Never introduce pseudo-observations.
        return self.model(dict(encoded, acquisition=False))


def build(train, arm):
    return Expert(train, arm)
