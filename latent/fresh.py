"""H3 disjoint custom holdout. The acoustic official test has only 16 unused objects.

python -Bu -m latent.fresh IDENT CHRONOS LEGACY EVOLVE H1 H2 OUT --workers 12

Acoustic uses the official validation partition for this custom holdout.
CFD and RB use custom holdouts drawn from the official training partitions.
Every trajectory from the six earlier manifests is excluded across all splits.
No development data or benchmark time anchors are changed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from evolve import data as old
from ident import panels, public_grid as grid
from phase import confirm, data


def _select(task, files, used):
    if task != "Acoustic":
        return old._select(task, files, used)
    valid = {f"{stem}-{i:03d}" for stem, meta in files.items()
             if stem.startswith("Acoustic-valid-") for i in range(meta["shape"][0])}
    fresh = valid - used
    if len(fresh) < 64:
        raise ValueError("insufficient disjoint acoustic validation trajectories")
    return sorted(fresh, key=lambda g: grid._sha(("evolve-v1|" + g).encode()))[:64]


def _plan(ident, chrono, legacy, evolve, first, second, task):
    expected, previous = confirm._plan(ident, chrono, legacy, evolve, first, task)
    source = task + ".source.json"
    meta = json.loads((second / source).read_bytes())
    for key, value in expected.items():
        if key != "splits" and meta.get(key) != value:
            raise ValueError(f"changed H2 metadata {task} {key}")
    for split in ("train", "val"):
        if meta["splits"][split] != expected["splits"][split]:
            raise ValueError("changed H2 development split " + task)
    test = meta["splits"]["test"]
    archive = second / f"{task}.test.npz"
    if (test["count"] != 64 or set(test["ranges"]) != set(previous)
            or panels.digest(archive) != test["sha256"]):
        raise ValueError("changed H2 test split " + task)
    with np.load(archive, allow_pickle=False) as z:
        if z["group"].tolist() != previous:
            raise ValueError("changed H2 test order " + task)
    used = old._groups(meta)
    for folder in (ident, chrono, legacy, evolve, first):
        used.update(old._groups(json.loads((folder / source).read_bytes())))
    if len(used) != meta["excluded_trajectory_count"] + 64:
        raise ValueError("prior split count mismatch " + task)
    groups = _select(task, meta["files"], used)
    if len(groups) != 64 or len(set(groups)) != 64 or used.intersection(groups):
        raise ValueError("invalid H3 selection " + task)
    meta["exclusions"].append(panels.digest(second / source))
    meta.update(excluded_trajectory_count=len(used), holdout="H3")
    if task == "Acoustic":
        meta.update(test_partition="custom holdout from official validation",
                    test_policy="next disjoint validation trajectories under evolve-v1")
    return meta, groups


def compile_task(ident, chrono, legacy, evolve, first, second, out, task, workers=12):
    meta, groups = _plan(ident, chrono, legacy, evolve, first, second, task)
    cache = out / ("cache_" + task)
    cache.mkdir(exist_ok=True, parents=True)
    for split in ("train", "val"):
        name = f"{task}.{split}.npz"
        bits = (second / name).read_bytes()
        if grid._sha(bits) != meta["splits"][split]["sha256"] or bits != (evolve / name).read_bytes():
            raise ValueError("invalid development archive " + name)
        data._save(out / name, bits)
    print(task, meta["test_partition"], "excluded", meta["excluded_trajectory_count"], flush=True)
    results = {}
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(4):
            jobs = {pool.submit(old._sample, meta, g, cache, None): g for g in groups if g not in results}
            for job in as_completed(jobs):
                try:
                    results[jobs[job]] = job.result()
                except RuntimeError:
                    continue
                if len(results) % 8 == 0:
                    print(task, len(results), flush=True)
            if len(results) == len(groups):
                break
    if len(results) != len(groups):
        raise RuntimeError(f"missing {len(groups) - len(results)} trajectories, rerun to resume")
    x, y, pins = zip(*(results[g] for g in groups))
    packet = BytesIO()
    np.savez(packet, x=np.stack(x), y=np.stack(y), group=np.asarray(groups))
    bits = packet.getvalue()
    data._save(out / f"{task}.test.npz", bits)
    meta["splits"]["test"] = dict(count=len(groups), sha256=grid._sha(bits), ranges=dict(zip(groups, pins)))
    data._save(out / f"{task}.source.json", (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode())
    print(task, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ident", "chrono", "legacy", "evolve", "first", "second", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--tasks", nargs="+", choices=data.TASKS, default=list(data.TASKS))
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    roots = (a.ident, a.chrono, a.legacy, a.evolve, a.first, a.second)
    if not 1 <= a.workers <= 32 or a.out.resolve() in {v.resolve() for v in roots}:
        p.error("use a separate output and 1..32 workers")
    for task in a.tasks:
        compile_task(*roots, a.out, task, a.workers)
