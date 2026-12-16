"""Deterministic sparse-source episodes for the response study.

The caller owns atlas.episodes.Stream and its caches. Only the frozen scorer
supplies evaluation rows. This module never opens a target evaluation split.
"""
from __future__ import annotations

import numpy as np
import torch

from atlas.episodes import Cases, Stream, identity, pack, reveal, scales, support
from types import SimpleNamespace


def source_stream(root, row, device):
    tasks = tuple(row["domains"])
    if row["track"] != "transfer":
        return Stream(root, tasks, device)
    # Episodic normalization is computed only from the reference objects.
    return SimpleNamespace(tasks=tasks, device=device, norm={},
                           train={t: Cases(root,t,'train') for t in tasks},
                           val={t: Cases(root,t,'val') for t in tasks})


def _domains(streams, row):
    tasks = tuple(row["domains"])
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) != set(streams.tasks):
        raise ValueError("Stream must contain exactly the declared training domains")
    return tasks


def _positive(row, key, default):
    n = int(row.get(key, default))
    if n <= 0:
        raise ValueError(f"{key} must be positive")
    return n


def _check_source(data, task):
    if getattr(data, "task", task) != task:
        raise ValueError("support and query must use the same task")
    if hasattr(data, "paths") and data.paths[0].parent.name != "train":
        raise ValueError("only training rows may supply support or normalization")


def _support_rows(train, rows, count, rng):
    # Exclude whole trajectories, counterfactual pairs and weather cells,
    # not just the particular frame or profile in the minibatch.
    groups = {str(r["group"]) for r in rows}
    entities = {str(r["entity"]) for r in rows if "entity" in r}
    selected = []
    # A permutation of indices is small even for CY. Load only those
    # examples visited until enough different groups have been selected.
    for index in rng.permutation(len(train)):
        item = train[int(index)]
        group = str(item["group"])
        if group in groups or ("entity" in item and str(item["entity"]) in entities):
            continue
        groups.add(group)
        if "entity" in item:
            entities.add(str(item["entity"]))
        selected.append(item)
        if len(selected) == count:
            return selected
    raise ValueError("too few disjoint support groups")


def _pack(rows, task, train, device, row, stats, rng):
    if not rows:
        raise ValueError("empty query batch")
    transfer = row["track"] in ("transfer", "heldout")
    examples = []
    if transfer:
        count = int(row.get("support_count", 16))
        if count < 0:
            raise ValueError("negative support_count")
        if count:
            _check_source(train, task)
            examples = _support_rows(train, rows, count, rng)
            stats = scales(examples)
        else:
            # Only channel dimensions are public. Do not visit train or
            # normalize with cached target-domain statistics in zero shot.
            c, t = rows[0]["y"].shape[-1], rows[0]["sy"].shape[-1]
            stats = identity(tuple(np.zeros(d) for d in (c, c, t, t)), task)
    elif stats is None:
        _check_source(train, task)
        stats = scales(train)
    ctx = support(examples)
    b, y, sy = pack(rows, stats, ctx, device)
    b["reading_width"] = rows[0]["sy"].shape[1]
    if examples:
        sb, target_y, sensor_y = pack(examples, stats, ctx, device)
        sb["reading_width"] = examples[0]["sy"].shape[1]
        full = sensor_y.new_ones(sensor_y.shape[:2], dtype=torch.bool)
        b["support"] = (reveal(sb, sensor_y, full), target_y, sensor_y)
    return b, y, sy


def pack_frozen(rows, task, train_cases, device, row, stats=None):
    """Use a fixed, nested support order across models, fit seeds and budgets.

    Pass train-only stats for ordinary evaluation. Transfer always recomputes
    its normalization from the selected support, even when stats is supplied.
    """
    return _pack(rows, task, train_cases, device, row, stats, np.random.default_rng(129))


def _nested(sy, rng):
    """Return a before mask and a disjoint single-site increment.

    Half the orders begin with the 16-site uniform panel, the rest random.
    Include an empty set, the 15-to-16 transition and the last available
    site, as well as intermediate budgets used in active acquisition.
    """
    n, k = sy.shape[:2]
    if not k:
        empty = sy.new_zeros((n, 0), dtype=torch.bool)
        return empty, empty.clone()
    order = rng.random((n, k))
    if k > 16:
        panel = np.arange(k) % max(1, k//16) == 0
        order += (rng.random((n, 1)) < .5) * (~panel[None, :])
    rank = np.argsort(np.argsort(order, axis=1), axis=1)
    budgets = sorted({j for j in (0, 1, 2, 4, 8, 15, 16, k-1) if j < k})
    size = rng.choice(budgets, size=(n, 1))
    masks = torch.as_tensor(np.stack([rank < size, rank == size]), device=sy.device)
    return masks[0], masks[1]


def train_batch(streams: Stream, row, step):
    """Sample controls, observations and sparse training labels, never validation."""
    tasks = _domains(streams, row)
    sequence = np.random.SeedSequence([int(row["seed"]), int(step), 129])
    # Separate streams keep query and mask exposure fixed if support changes.
    query_rng, context_rng, mask_rng = map(np.random.default_rng, sequence.spawn(3))
    task = tasks[int(query_rng.integers(len(tasks)))]
    data = streams.train[task]
    _check_source(data, task)
    indices = query_rng.integers(len(data), size=_positive(row, "batch_size", 8))
    rows = [data[int(i)] for i in indices]
    stats = None if row["track"] in ("transfer", "heldout") else streams.norm[task]
    b, y, sy = _pack(rows, task, data, streams.device, row, stats, context_rng)
    return b, y, sy, *_nested(sy, mask_rng)


def validation_batches(streams: Stream, row):
    """Yield source-domain validation queries with train-only context."""
    size = _positive(row, "batch_size", 8)
    limit = _positive(row, "val_cases", 128)
    for task in _domains(streams, row):
        data = streams.val[task]
        if hasattr(data, "paths") and data.paths[0].parent.name != "val":
            raise ValueError("expected source validation rows")
        n = min(limit, len(data))
        indices = np.linspace(0, len(data)-1, n, dtype=int)
        stats = None if row["track"] in ("transfer", "heldout") else streams.norm[task]
        for start in range(0, n, size):
            rows = [data[int(i)] for i in indices[start:start+size]]
            yield task, *pack_frozen(rows, task, streams.train[task], streams.device, row, stats)
