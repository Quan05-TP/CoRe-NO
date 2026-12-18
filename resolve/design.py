"""Single-site design for a finite family of exact 2-D plane waves.

At time zero, four compact strips in x independently perturb velocity with
unknown signs. Three cross the target and one only affects the exterior
through the forecast horizon. Each traveling component is a translate of
the step in twins.py. The choice of site uses the known source family and
its simulated responses. No target observations enter the design.

Each class contains hypotheses with exactly equal raw readings. Its radius
uses worst squared error, normalized by the number of target coordinates.
The joint target concatenates midpoint and signed change, giving each half
the loss. The score of a layout is the largest class radius. This is a
finite noise-free information limit. The held-out radius allows the decoder
to know the second family after the layout is fixed. The separate transfer
test freezes the decoder on the source family.
"""
from itertools import product
import json

import numpy as np

from evolve.panel import MASK
from .game import solve
from .twins import SPEED, _step


OUTSIDE = np.ones((20, 20), dtype=bool)
OUTSIDE[5:15, 5:15] = False
OLD = np.argwhere(MASK)
NEW = np.argwhere(OUTSIDE & ~MASK)
CORE = np.indices((10, 10)).reshape(2, -1).T + 5


def library(held=False, shift=False):
    """Simulated wave histories at all sites, plus two future fields."""
    speed = .18 if held else SPEED
    centers = np.array([6, 9, 12, 2 if held else 1])
    amplitudes = [.5, .87, .37, 6.] if held else [.45, 1., .6, 5.]
    signs = np.array(list(product((-1., 1.), repeat=4)))
    def waves(sites, times):
        x, y = sites.T
        travel = speed * np.asarray(times)[:, None]
        common = np.cos((.45 if held else .63) * (y-travel))
        dx = x[:, None] - centers
        if shift:
            # Rotate only the strongest interior strip by a quarter turn.
            dx[:, 1] = y - centers[1]
        pulse = _step((dx+travel[..., None])/speed) - _step((dx-travel[..., None])/speed)
        return common + np.einsum("nk,tsk->nts", signs*amplitudes, pulse)
    traces = waves(np.vstack((OLD, NEW)), range(5))
    fields = waves(CORE, [5, 6])
    return traces, fields


def targets(fields):
    midpoint = fields.mean(1)
    change = fields[:, 1]-fields[:, 0]
    return dict(joint=np.hstack((midpoint, change)), midpoint=midpoint,
                change=change, field=fields.reshape(len(fields), -1))


def _menu(traces):
    """Index zero is unchanged. The remaining rows are all genuine swaps."""
    n = len(OLD)
    if traces.shape != (len(traces), 5, n+len(NEW)) or not np.isfinite(traces).all():
        raise ValueError("expected finite wave histories at all exterior sites")
    layouts = np.tile(np.arange(n), (1 + n*len(NEW), 1))
    idx = np.arange(len(layouts)-1)
    layouts[idx+1, idx//len(NEW)] = n + idx%len(NEW)
    return layouts


def _partitions(traces, layouts):
    """A site distinguishes two hypotheses iff any of its readings differ."""
    i, j = np.triu_indices(len(traces), k=1)
    distinguish = np.any(traces[i] != traces[j], axis=1).T
    keys, ids = np.unique(np.packbits(distinguish[layouts].any(1), axis=1),
                          axis=0, return_inverse=True)
    groups = []
    for key in keys:
        eq = np.eye(len(traces), dtype=bool)
        eq[i, j] = ~np.unpackbits(key, count=len(i)).astype(bool)
        eq[j, i] = eq[i, j]
        groups.append([np.flatnonzero(row) for row in np.unique(eq, axis=0)])
    return groups, ids.ravel()


def evaluate(traces, fields, layouts):
    """Return a lower and upper bound per target per layout."""
    groups, ids = _partitions(traces, layouts)
    result = {}
    for key, values in targets(fields).items():
        ranges = []
        for sets in groups:
            games = [solve(values[s]) for s in sets]
            ranges.append([max(g.lower for g in games), max(g.upper for g in games)])
        result[key] = np.array(ranges)[ids]
    return result


def choose(traces, fields):
    """Select on source simulations alone. Ties follow row-major site order."""
    menu = _menu(traces)
    values = evaluate(traces, fields, menu)
    variance = traces.var(0).mean(0)[menu].sum(1)
    choices = dict(ring=0, target=int(values["joint"][:, 1].argmin()),
                   variance=int(variance.argmax()))
    return menu, choices, values


def transfer(layout, source, query):
    """Nearest source history with a minimax decoder within each exact tie."""
    traces, fields = source
    train = traces[:, :, layout].reshape(len(traces), -1)
    reps, groups = np.unique(train, axis=0, return_inverse=True)
    reps = reps.reshape(len(reps), -1)
    ids = groups.ravel()
    actions = np.stack([solve(targets(fields[ids == i])["joint"]).action
                        for i in range(len(reps))])
    x = query[:, :, layout].reshape(len(query), -1)
    indices = ((x[:, None]-reps)**2).sum(2).argmin(1)
    return actions[indices]


def summary():
    train = library()
    menu, choices, source = choose(*train)
    x, y = library(held=True)
    held = evaluate(x, y, menu[list(choices.values())])
    shifted = library(held=True, shift=True)
    changed = {}
    for name, idx in choices.items():
        if idx:
            i, j = divmod(idx-1, len(NEW))
            changed[name] = dict(removed=OLD[i].tolist(), added=NEW[j].tolist())
    optima = {}
    for name, bounds in source.items():
        lo, hi = bounds.min(0)
        optima[name] = dict(lower=float(lo), upper=float(hi),
                            selected_gap=float(bounds[choices["target"], 1]-lo))
    def scores(values, indices):
        return {role: {key: float(v[idx, 1]) for key, v in values.items()}
                for role, idx in indices.items()}
    def frozen(query, truth):
        out = {}
        for name, i in choices.items():
            pred = transfer(menu[i], train, query)
            out[name] = float(((pred-targets(truth)["joint"])**2).mean(1).max())
        return out
    return dict(hypotheses=16, exchanges=len(menu)-1, changes=changed,
                source=scores(source, choices), source_optima=optima,
                held=scores(held, {k: j for j, k in enumerate(choices)}),
                frozen_worst_joint=dict(held=frozen(x, y), shifted=frozen(*shifted)),
                uniform_swap_mean={k: float(v[1:, 1].mean()) for k, v in source.items()})


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
