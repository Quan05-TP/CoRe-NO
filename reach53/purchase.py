"""Mask-enforced protocol for a retrospective archive.

Only the curator can read unpurchased sites. A policy is given a copy of
the common history and public geometry. The reader sees just 75 scalar
values, coordinates and a validity mask. No action index enters the fit.
"""
from dataclasses import dataclass
import numpy as np
from .geometry import PAIRS, READS, COMMON


@dataclass(frozen=True)
class Purchase:
    values: np.ndarray
    coordinates: np.ndarray
    available: np.ndarray

    def __post_init__(self):
        n = len(self.values)
        assert self.coordinates.shape == (n, READS, 3)
        assert self.values.shape == self.available.shape == (n, READS)
        assert self.available.dtype == bool and np.isfinite(self.coordinates).all()
        assert np.isfinite(self.values).all() and (self.values[~self.available] == 0).all()


def history(frames, layout, lag):
    """Gather clocks by explicit native indices. End tick is -lag."""
    idx = np.asarray(layout.times(lag)) + frames.shape[1] - 1
    if idx.min() < 0:
        raise ValueError("incomplete exterior history")
    assert frames.ndim == 3 and frames.shape[-1] == 33
    return frames[:, idx]


def buy(frames, layout, lag, dt, policy=None, *, condition="clean", seed=0):
    x = history(frames, layout, lag)
    n, f, _ = x.shape
    dt = np.broadcast_to(np.asarray(dt).reshape(-1), (n,))
    assert (dt > 0).all() and np.isfinite(dt).all()
    xy = np.asarray(layout.sites(), float) + .5
    if policy is None:
        ids = np.broadcast_to(layout.ids(), (n, READS // f))
        actions = np.zeros(n, dtype=int)
    else:
        if f != 3 or condition != "clean":
            raise ValueError("active protocol is 23 x 3, then 2 x 3")
        common = x[:, :, :len(COMMON)].copy()
        # The policy cannot retain a view of the unqueried buffer.
        actions = np.asarray(policy(common, xy.copy(), np.asarray(layout.times()) * dt[:, None]))
        if (actions.shape != (n,) or actions.dtype.kind not in "iu"
                or np.any(actions < 0) or np.any(actions >= len(PAIRS))):
            raise ValueError("one admissible pair required per row")
        ids = np.concatenate([np.broadcast_to(COMMON, (n, 23)), np.asarray(PAIRS)[actions] + 23], axis=1)
    values = np.take_along_axis(x, ids[:, None], axis=2).astype("f", copy=True)
    xyz = np.broadcast_to(xy[ids][:, None], values.shape + (2,))
    tc = np.broadcast_to((np.asarray(layout.times())[None, :, None] *
                          dt[:, None, None]), values.shape)
    coord = np.concatenate([xyz, tc[..., None]], axis=-1)
    mask = np.ones_like(values, dtype=bool)
    rng = np.random.default_rng(seed)
    if condition == "noisy":
        values += .05 * values.std((1, 2), keepdims=True) * rng.standard_normal(values.shape)
    elif condition == "missing":
        k = ids.shape[1] // 5
        drop = np.argsort(rng.random(ids.shape), axis=1)[:, :k]
        np.put_along_axis(mask, drop[:, None], False, axis=2)
        values[~mask] = 0.
    elif condition != "clean":
        raise ValueError(condition)
    packet = Purchase(values.reshape(n, READS), coord.reshape(n, READS, 3).astype("f"),
                      mask.reshape(n, READS))
    return packet, actions


def extract(blocks, center, pitch, layout):
    """Curator extracts the field without interpolation, imputation, or cropping."""
    from .geometry import CORE
    assert blocks.ndim == 4 and pitch in (1, 2, 3, 4, 5, 6)
    def select(points):
        xy = np.asarray(points, int) * pitch + np.asarray(center, int)
        if (xy < 0).any() or (xy >= np.asarray(blocks.shape[2:])).any():
            raise ValueError("out of domain")
        return blocks[:, :, xy[:, 0], xy[:, 1]]
    core = select(CORE)
    return select(layout.sites()), core[:, -1] - core[:, -2]
