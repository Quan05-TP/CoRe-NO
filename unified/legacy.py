"""Cross-fitted physics predictions for the six Atlas development systems.

prepare(task, root, device) returns (train, val) in physical field units.
Each scalar field uses the same ordered dictionary, with no task or channel
ID in its features:

    0,1  fixed primary estimate and simpler estimate
    2,3  the same pair at Gaussian width 1/16 in unit-domain coordinates
    4,5  the same pair at Gaussian width 3/16

Smoothing integrates *predictions* on the requested cloud. It does not
interpolate measured fields. Training predictions are out of fold, including
the normalization and calibration of the underlying physical operators.
Validation uses all training objects. HX and LDC require their original
dense center development views. No held-out split is supported.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch

from atlas import episodes
from nextop import data


PRIORS = {
    "HX": ("ContinuityPRESS", "MeshLinear"),
    "LDC": ("ContinuityPRESS", "MeshLinear"),
    "PO": ("WeakModes", "Variational"),
    "EL": ("WeakModes", "Variational"),
    "CY": ("FlowRidge", "FlowPotential"),
    "AR": ("FlowRidge", "FlowPotential"),
}
TASKS = tuple(PRIORS)
WIDTHS = (1. / 16., 3. / 16.)
F_DIM = 2 * (1 + len(WIDTHS))
FOLDS = 4


def _load(task, root):
    """Use exactly the existing independent, filename-hashed pilot panels."""
    if task not in PRIORS:
        raise ValueError("expected a public Atlas system")
    root = Path(root)
    if (root / task).is_symlink():
        raise ValueError("linked task directory")
    if task in data.CENTERS:
        path = Path(os.environ.get("NEXTOP_CENTER_ROOT") or root) / data.CENTERS[task][0]
        if path.is_symlink():
            raise ValueError("linked development directory")
        val = data._dense(path / "val.npz", task, 96, root)
    else:
        val = data._atlas(root, task, "val", 96)
    train = data._atlas(root, task, "train", 512, {r["group"] for r in val})
    return train, val


def _panel(rows, channels):
    n = len(rows)
    m = max(len(r["q"]) for r in rows)
    q = np.zeros((n, m, 2), "f4")
    y = np.zeros((n, m, channels), "f4")
    w = np.zeros((n, m), "f4")
    for i, r in enumerate(rows):
        k = len(r["q"])
        if r["y"].shape != (k, channels):
            raise ValueError("inconsistent output channels")
        q[i, :k] = r["q"]
        y[i, :k] = r["y"]
        w[i, :k] = r["w"] / r["w"].sum()
    return dict(group=np.asarray([r["group"] for r in rows], dtype=str),
                q=q, y=y, w=w, f=np.zeros((*y.shape, F_DIM), "f4"))


def _pair(task, fit, public):
    """Only fitted operators from nextop. No extra neural training or tuning."""
    primary, alternative = PRIORS[task]
    if primary == "ContinuityPRESS":
        from nextop.continuity import Continuity
        from nextop.mesh import Mesh
        first = Continuity(fit, primary)(public)
        second = Mesh(fit, mode="linear")(public)
    elif primary == "WeakModes":
        from nextop.variational import Variational
        first = Variational(fit, order=12)(public)
        second = Variational(fit, order=0)(public)
    else:
        from nextop.flow import Flow
        model = Flow(fit, primary)
        features = model.encode(public)
        first = model(features)
        second = Flow(fit, alternative)(features)
    return torch.stack((first, second), -1)


def _predict(task, references, targets, device):
    stats = episodes.scales(references)
    fit = data._packed(references, stats, device)
    # Targets enter the packer with shape-only placeholders, even for the
    # out-of-fold training predictions. Standardization uses references only.
    channels = len(stats[0])
    empty = [dict(r, y=np.zeros((len(r["q"]), channels), "f4")) for r in targets]
    public = data._packed(empty, stats, device)
    del public["y"]
    pair = _pair(task, fit, public)[:, :, :channels]
    offset = public["ymean"][:, None, :channels, None]
    scale = public["ystd"][:, None, :channels, None]
    values = pair.double() * scale + offset
    values.masked_fill_(public["w"][:, :, None, None] == 0, 0.)
    return values.float().cpu().numpy()


def _smooth(panel):
    """Quadrature-weighted Gaussian averages on the unpadded public cloud."""
    f = panel["f"]
    cached = None
    for i, (q, w) in enumerate(zip(panel["q"], panel["w"])):
        valid = w > 0
        x = q[valid]
        weight = w[valid]
        key = (x.tobytes(), weight.tobytes())
        if key != cached:
            d = cdist(x, x, metric="sqeuclidean")
            kernels = []
            for width in WIDTHS:
                k = np.exp(-.5 * d / width**2) * weight[None]
                kernels.append(k / k.sum(1, keepdims=True))
            cached = key
        pair = f[i, valid, :, :2].reshape(len(x), -1)
        for j, kernel in enumerate(kernels, 1):
            f[i, valid, :, 2*j:2*j+2] = (kernel @ pair).reshape(len(x), -1, 2)
    if not np.isfinite(f).all():
        raise ValueError("nonfinite physics estimates")


@torch.no_grad()
def prepare(task, root, device):
    """Build one shared feature cache per task, independent of model seed.

    root points to Atlas data. NEXTOP_CENTER_ROOT may point to the parent
    of HXN and LDN. Each NumPy panel contains f[N,Q,C,6], y[N,Q,C],
    q[N,Q,2], w[N,Q] (zero for padding) and group[N] (Unicode).
    """
    train, val = _load(task, root)
    if len(train) < 6 or not val:
        raise ValueError("insufficient independent objects for cross-fitting")
    groups = [r["group"] for rows in (train, val) for r in rows]
    if len(set(groups)) != len(groups):
        raise ValueError("duplicate or overlapping groups")
    channels = train[0]["y"].shape[1]
    a, b = _panel(train, channels), _panel(val, channels)
    # data._atlas already salted and ordered the files independently of
    # labels. Balance folds on this order and retain the original row order.
    fold = np.arange(len(train)) % FOLDS
    for j in range(FOLDS):
        ids = np.flatnonzero(fold == j)
        refs = [train[i] for i in np.flatnonzero(fold != j)]
        pred = _predict(task, refs, [train[i] for i in ids], device)
        a["f"][ids, :pred.shape[1], :, :2] = pred
    b["f"][..., :2] = _predict(task, train, val, device)
    _smooth(a)
    _smooth(b)
    return a, b
