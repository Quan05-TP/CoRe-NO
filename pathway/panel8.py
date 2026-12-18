"""Disjoint H8 trajectories from the H7 sources and development splits.

python -Bu -m pathway.panel8 IDENT CHRONOS LEGACY EVOLVE H1 H2 H3 H4 H5 H6 H7 RAW PUBLIC
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from candidate import fresh
from evolve import data as old, panel
from ident import panels, public_grid as grid
from phase import data
from subspace import panel7


def select_rb(files, used):
    """H7's order, exhausting a short stratum and skipping empty ones."""
    strata = defaultdict(list)
    for stem, f in files.items():
        if not stem.startswith("RB-"):
            continue
        condition = stem.split("Rayleigh_")[-1]
        if condition in old.PILOT + old.EARLY_TEST:
            continue
        strata[condition].extend(g for i in range(f["shape"][0])
                                 if (g := f"{stem}-{i:03d}") not in used)
    if len(strata) != 26:
        raise ValueError("changed RB inventory")

    def key(g):
        return grid._sha(("evolve-v1|" + g).encode())

    def priority(g):
        return panel7.ORDER.index(g.split("-", 2)[1]), key(g)

    for v in strata.values():
        v.sort(key=priority)
    selected = [strata[c][i] for i in range(64) for c in sorted(strata, key=key)
                if len(strata[c]) > i][:64]
    if len(set(selected)) != 64 or used.intersection(selected):
        raise ValueError("insufficient disjoint RB trajectories")
    return selected, {k: len(v) for k, v in strata.items()}


def plan(roots, task):
    if len(roots) != 11:
        raise ValueError("expected eleven prior ledgers")
    name = task + ".source.json"
    expected, ids, previous = panel7.plan(roots[:-1], task)
    doc = json.loads((roots[-1]/name).read_bytes())
    test = doc["splits"]["test"]
    expected["splits"]["test"] = test
    archive = roots[-1]/(task + ".test.npz")
    if (doc != expected or test["count"] != 64 or set(test["ranges"]) != set(ids)
            or panels.digest(archive) != test["sha256"]):
        raise ValueError("changed H7 source or test split")
    with np.load(archive, allow_pickle=False) as z:
        if z["group"].tolist() != ids:
            raise ValueError("changed H7 test order")
    previous.update(test["ranges"].values())
    used = set().union(*(old._groups(json.loads((root/name).read_bytes())) for root in roots))
    if len(used) != doc["excluded_trajectory_count"] + 64:
        raise ValueError("prior split count mismatch")
    if task == "RB":
        groups, available = select_rb(doc["files"], used)
        doc["available_by_condition_before_H8"] = available
    else:
        groups = panel7.select(task, doc["files"], used)
    fresh.disjoint_ranges(doc, groups, used)
    counts = Counter(g.split("-", 2)[1] if task != "CFD" else "train" for g in groups)
    doc["exclusions"].append(panels.digest(roots[-1]/name))
    doc.update(excluded_trajectory_count=len(used), holdout="H8",
               selection="H8 priority test, validation, train, then evolve-v1 hash within each stratum",
               test_policy="RB round robin by Rayleigh/Prandtl skipping exhausted strata, Acoustic pooled, CFD evolve-v1",
               test_partition="custom holdout from " + ", ".join(
                   f"official {s} ({counts[s]})" for s in panel7.ORDER if counts[s]),
               partition_counts=dict(counts))
    return doc, groups, previous


def compile_task(roots, out, task, workers=12):
    meta, groups, previous = plan(roots, task)
    cache = out/("cache_" + task)
    cache.mkdir(exist_ok=True, parents=True)
    for split in ("train", "val"):
        name = f"{task}.{split}.npz"
        bits = (roots[-1]/name).read_bytes()
        if grid._sha(bits) != meta["splits"][split]["sha256"] or bits != (roots[3]/name).read_bytes():
            raise ValueError("invalid development archive " + name)
        data._save(out/name, bits)
    print(task, meta["test_partition"], "excluded", meta["excluded_trajectory_count"], flush=True)
    results = {}
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(3):
            jobs = {pool.submit(old._sample, meta, g, cache, None):g for g in groups if g not in results}
            for job in as_completed(jobs):
                try:
                    results[jobs[job]] = job.result()
                except RuntimeError:
                    continue
                if len(results) % 16 == 0:
                    print(task, len(results), flush=True)
            if len(results) == len(groups):
                break
    if len(results) != len(groups):
        raise RuntimeError("missing trajectories, rerun to resume " + task)
    x, y, pins = zip(*(results[g] for g in groups))
    if len(set(pins)) != len(groups) or previous.intersection(pins):
        raise ValueError("duplicate raw range " + task)
    panel7.check_readings(roots, task, np.stack(x)[:, :, panel.MASK])
    packet = BytesIO()
    np.savez(packet, x=np.stack(x), y=np.stack(y), group=np.asarray(groups))
    bits = packet.getvalue()
    data._save(out/f"{task}.test.npz", bits)
    meta["splits"]["test"] = dict(count=len(groups), sha256=grid._sha(bits), ranges=dict(zip(groups, pins)))
    data._save(out/f"{task}.source.json", (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=11)
    parser.add_argument("raw", type=Path)
    parser.add_argument("public", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    paths = [p.resolve() for p in [*args.roots, args.raw, args.public]]
    if not 1 <= args.workers <= 32 or len(set(paths)) != len(paths):
        parser.error("use unique inputs and outputs with 1..32 workers")
    if any(p in args.public.resolve().parents or args.public.resolve() in p.parents for p in paths[:-1]):
        parser.error("separate public output from labeled archives")
    for task in ("Acoustic", "RB", "CFD"):
        compile_task(args.roots, args.raw, task, args.workers)
    panel.export(args.raw, args.public)
    print("H8 public", panel.sha(args.public/"manifest.json"))
