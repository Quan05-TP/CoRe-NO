"""H4 independent replication using the same H3 selection and development data.

python -Bu -m latent.replicate IDENT CHRONOS LEGACY EVOLVE H1 H2 H3 OUT --workers 12

No test labels from H3 or preceding panels are needed to select H4.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from evolve import data as old
from ident import panels, public_grid as grid
from phase import data
from . import fresh


def _plan(ident, chrono, legacy, evolve, first, second, third, task):
    earlier = (ident, chrono, legacy, evolve, first, second)
    expected, previous = fresh._plan(*earlier, task)
    name = task + ".source.json"
    meta = json.loads((third / name).read_bytes())
    if (meta.keys() != expected.keys()
            or any(meta[k] != expected[k] for k in expected if k != "splits")):
        raise ValueError("changed H3 protocol " + task)
    if set(meta["splits"]) != {"train", "val", "test"}:
        raise ValueError("unexpected H3 splits " + task)
    for split in ("train", "val"):
        if meta["splits"][split] != expected["splits"][split]:
            raise ValueError("changed H3 development split " + task)
    part = meta["splits"]["test"]
    archive = third / f"{task}.test.npz"
    if (part["count"] != 64 or set(part["ranges"]) != set(previous)
            or panels.digest(archive) != part["sha256"]):
        raise ValueError("changed H3 test split " + task)
    with np.load(archive, allow_pickle=False) as z:
        if z["group"].tolist() != previous:
            raise ValueError("changed H3 test order " + task)
    used = old._groups(meta)
    for folder in earlier:
        used.update(old._groups(json.loads((folder / name).read_bytes())))
    if len(used) != meta["excluded_trajectory_count"] + 64:
        raise ValueError("prior split count mismatch " + task)
    groups = fresh._select(task, meta["files"], used)
    if len(groups) != 64 or len(set(groups)) != 64 or used.intersection(groups):
        raise ValueError("invalid H4 selection " + task)
    meta["exclusions"].append(panels.digest(third / name))
    meta.update(excluded_trajectory_count=len(used), holdout="H4")
    return meta, groups


def compile_task(ident, chrono, legacy, evolve, first, second, third, out, task, workers=12):
    meta, groups = _plan(ident, chrono, legacy, evolve, first, second, third, task)
    cache = out / ("cache_" + task)
    cache.mkdir(exist_ok=True, parents=True)
    for split in ("train", "val"):
        name = f"{task}.{split}.npz"
        bits = (third / name).read_bytes()
        if grid._sha(bits) != meta["splits"][split]["sha256"] or bits != (evolve / name).read_bytes():
            raise ValueError("invalid development archive " + name)
        data._save(out / name, bits)
    print(task, meta["test_partition"], "excluded", meta["excluded_trajectory_count"], flush=True)

    def sample(g):
        return old._sample(meta, g, cache, None)

    with ThreadPoolExecutor(workers) as pool:
        x, y, pins = zip(*pool.map(sample, groups))
    if len(set(pins)) != len(groups) or set(pins).intersection(meta["splits"]["test"]["ranges"].values()):
        raise ValueError("duplicate raw range " + task)
    packet = BytesIO()
    np.savez(packet, x=np.stack(x), y=np.stack(y), group=np.asarray(groups))
    bits = packet.getvalue()
    data._save(out / f"{task}.test.npz", bits)
    meta["splits"]["test"] = dict(count=len(groups), sha256=grid._sha(bits), ranges=dict(zip(groups, pins)))
    data._save(out / f"{task}.source.json", (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode())
    print(task, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ident", "chrono", "legacy", "evolve", "first", "second", "third", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--tasks", nargs="+", choices=data.TASKS, default=list(data.TASKS))
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    roots = (a.ident, a.chrono, a.legacy, a.evolve, a.first, a.second, a.third)
    if not 1 <= a.workers <= 32 or a.out.resolve() in {v.resolve() for v in roots}:
        p.error("use a separate output and 1..32 workers")
    for task in a.tasks:
        compile_task(*roots, a.out, task, a.workers)
