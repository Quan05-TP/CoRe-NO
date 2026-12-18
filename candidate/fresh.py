"""H6. Preserve Evolve development files and exclude nine previous ledgers.

python -Bu -m candidate.fresh IDENT CHRONOS LEGACY EVOLVE H1 H2 H3 H4 H5 RAW PUBLIC
The raw directory includes labels. Train and query using PUBLIC only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from evolve import data as old, panel
from ident import panels, public_grid as grid
from latent import fifth, fresh
from phase import data


def disjoint_ranges(meta, groups, used):
    """Reject aliases even when the trajectory IDs themselves are distinct."""
    intervals = []
    for g in [*groups, *sorted(used)]:
        # Prior metadata can include modalities absent in this export.
        if g in used and g.rsplit("-", 1)[0] not in meta["files"]:
            continue
        url, start, size, _, _ = old._range(meta, g)
        intervals.append((url, start, start+size))
    ordered = sorted(intervals)
    for (a, _, end), (b, start, _) in zip(ordered, ordered[1:]):
        if a == b and start < end:
            raise ValueError("overlapping trajectory byte intervals")


def _plan(roots, task):
    earlier, last = roots[:-1], roots[-1]
    expected, ids = fifth._plan(*earlier, task)
    name = task + ".source.json"
    doc = json.loads((last / name).read_bytes())
    test = doc["splits"]["test"]
    expected["splits"]["test"] = test
    if doc != expected:
        raise ValueError("changed H5 protocol or development split " + task)
    archive = last / f"{task}.test.npz"
    if (test["count"] != 64 or set(test["ranges"]) != set(ids)
            or panels.digest(archive) != test["sha256"]):
        raise ValueError("changed H5 archive " + task)
    with np.load(archive, allow_pickle=False) as z:
        if z["group"].tolist() != ids:
            raise ValueError("changed H5 test order " + task)
    used = old._groups(doc)
    for root in earlier:
        used.update(old._groups(json.loads((root / name).read_bytes())))
    if len(used) != doc["excluded_trajectory_count"] + 64:
        raise ValueError("prior split count mismatch " + task)
    groups = fresh._select(task, doc["files"], used)
    if len(groups) != 64 or len(set(groups)) != 64 or used.intersection(groups):
        raise ValueError("invalid H6 selection " + task)
    disjoint_ranges(doc, groups, used)
    doc["exclusions"].append(panels.digest(last / name))
    doc.update(excluded_trajectory_count=len(used), holdout="H6")
    return doc, groups


def _pins(x):
    if isinstance(x, dict):
        for value in x.values():
            yield from _pins(value)
    elif isinstance(x, list):
        for value in x:
            yield from _pins(value)
    elif isinstance(x, str):
        yield x


def compile_task(roots, out, task, workers=12):
    meta, groups = _plan(roots, task)
    cache = out / ("cache_" + task)
    cache.mkdir(exist_ok=True, parents=True)
    for split in ("train", "val"):
        name = f"{task}.{split}.npz"
        bits = (roots[-1] / name).read_bytes()
        if grid._sha(bits) != meta["splits"][split]["sha256"] or bits != (roots[3] / name).read_bytes():
            raise ValueError("invalid development archive " + name)
        data._save(out / name, bits)
    print(task, meta["test_partition"], "excluded", meta["excluded_trajectory_count"], flush=True)
    results = {}
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(3):
            todo = {pool.submit(old._sample, meta, g, cache, None):g for g in groups if g not in results}
            for job in as_completed(todo):
                try:
                    results[todo[job]] = job.result()
                except RuntimeError:
                    continue
            if len(results) == len(groups):
                break
    if len(results) != len(groups):
        raise RuntimeError("missing trajectories, rerun to resume " + task)
    x, y, pins = zip(*(results[g] for g in groups))
    previous = set()
    for root in roots:
        doc = json.loads((root / (task + ".source.json")).read_bytes())
        for part in doc["splits"].values():
            previous.update(_pins(part.get("ranges", part.get("ranges_sha256", {}))))
    if len(set(pins)) != len(groups) or previous.intersection(pins):
        raise ValueError("duplicate raw range " + task)
    packet = BytesIO()
    np.savez(packet, x=np.stack(x), y=np.stack(y), group=np.asarray(groups))
    bits = packet.getvalue()
    data._save(out / f"{task}.test.npz", bits)
    meta["splits"]["test"] = dict(count=len(groups), sha256=grid._sha(bits), ranges=dict(zip(groups, pins)))
    data._save(out / f"{task}.source.json", (json.dumps(meta,sort_keys=True,indent=2) + "\n").encode())
    print(task, "done", grid._sha(bits), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=9)
    parser.add_argument("raw", type=Path)
    parser.add_argument("public", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    paths = [p.resolve() for p in [*args.roots, args.raw, args.public]]
    if not 1 <= args.workers <= 32 or len(set(paths)) != len(paths):
        parser.error("use unique inputs and outputs with 1..32 workers")
    if any(p in args.public.resolve().parents or args.public.resolve() in p.parents for p in paths[:-1]):
        parser.error("separate public output from labeled archives")
    for task in panel.TASKS:
        compile_task(args.roots, args.raw, task, args.workers)
    panel.export(args.raw, args.public)
    print("H6 public", panel.sha(args.public/"manifest.json"))
