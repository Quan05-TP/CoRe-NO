"""Finite observation experiment. Coordinates are integers in a target-pitch grid.

The center is between sites -1 and 0. Sensor locations, time stamps and masks
are public to every reader. Candidate values and interior histories are private.
"""
from itertools import combinations
from dataclasses import dataclass
import numpy as np

CORE = tuple((i, j) for i in range(-2, 2) for j in range(-2, 2))
GAPS = (4, 8, 14)
STEPS = (1, 2)
LAGS = (0, 1, 2)
READS = 75
PAIRS = tuple(combinations(range(10), 2))
FIXED = tuple(range(25))
COMMON = tuple(range(23))
FIFTEEN = (0, 1, 3, 4, 6, 8, 9, 11, 12, 13, 15, 16, 18, 20, 21)


def rot(p, turns):
    x, y = p
    for _ in range(turns):
        x, y = -1 - y, x
    return x, y


@dataclass(frozen=True)
class Layout:
    gap: int = 4
    spacing: int = 1
    back: int = 16
    skew: int = 0
    step: int = 1
    frames: int = 3

    def __post_init__(self):
        assert 4 <= self.gap < self.back <= 18 and self.spacing in (1, 2, 3)
        assert self.frames in (3, 5) and self.step in STEPS and 0 <= self.skew <= 3
        assert len(self.sites()) == len(set(self.sites())) == 33
        assert all(max(abs(x + .5), abs(y + .5)) >= 1.5 + self.gap for x, y in self.sites())
        assert not set(self.sites()).intersection(CORE)

    def sites(self):
        # Preserve the original Cross ordering and the last two slots.
        a, b = -2 - self.gap, -2 - self.back
        row = ((-2, -1, 0, 1), (-4, -2, 1, 3), (-3, -1, 0, 2))[self.spacing - 1]
        shift = ((0, 0, 0, 0), (1, -1, 1, -1), (1, 1, -1, -1), (-1, 0, 1, 0))[self.skew]
        points = []
        for i in range(4):
            points.extend(rot((a, y + shift[i]), i) for y in row)
            points.extend(rot((b, y + shift[i]), i) for y in row[1:3])
        points.append(rot((b, row[3] + shift[1]), 1))
        # Eight unused corner/oblique sensors, plus two slots of Cross.
        points.extend(rot((a, a), i) for i in range(4))
        points.extend(rot((a - 1, -1 - a), i) for i in range(4))
        return tuple(points)

    def times(self, lag=0):
        assert lag in LAGS
        return tuple(-self.step * t - lag for t in reversed(range(self.frames)))

    def ids(self, action=0):
        if self.frames == 5:
            assert action == 0
            return FIFTEEN
        u, v = PAIRS[action]
        return COMMON + (23 + u, 23 + v)

    def xy(self, action=0):
        return np.asarray(self.sites())[list(self.ids(action))]

    def view(self, action=0):
        # Relative to the last measured time, regardless of forecast lead.
        xy = self.xy(action) + .5
        out = np.array([(x, y, t) for t in self.times() for x, y in xy], dtype=np.float32)
        assert out.shape == (READS, 3)
        return out


CROSS = Layout(back=5)
PRIMARY = tuple(Layout(gap=g, spacing=r, step=d) for g in GAPS for r in (1, 2) for d in STEPS)
UNSEEN = tuple(Layout(gap=g, spacing=3, skew=2, step=d) for g in GAPS for d in STEPS)
LONG = tuple(Layout(gap=g, frames=5, step=d) for g in GAPS for d in STEPS)
TEST = PRIMARY + UNSEEN + LONG + (CROSS,)
ACTIVE = tuple(Layout(gap=g, step=d) for g in GAPS for d in STEPS)
DEV = tuple(Layout(gap=g, spacing=r, back=b, skew=s, step=d, frames=f)
            for g in (4, 6, 8, 11, 14) for b in (g + 1, 16)
            for r in (1, 2) for d in STEPS for s in (0, 1, 3) for f in (3, 5))
assert set(PRIMARY + LONG + (CROSS,)) <= set(DEV)
assert not set(UNSEEN).intersection(DEV)
