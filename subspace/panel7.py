"""H7. Five exterior frames and two future core frames with H6 development unchanged.

python -Bu -m subspace.panel7 IDENT CHRONOS LEGACY EVOLVE H1 H2 H3 H4 H5 H6 RAW PUBLIC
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

ORDER = ("test", "valid", "train")


def select(task, files, used):
    if task == "CFD":
        return old._select(task, files, used)
    if task not in ("RB", "Acoustic"):
        raise ValueError("unexpected task")

    def key(g):
        return grid._sha(("evolve-v1|" + g).encode())

    def priority(g):
        return ORDER.index(g.split("-", 2)[1]), key(g)

    pools = defaultdict(list)
    for stem, f in files.items():
        if not stem.startswith(task + "-"):
            continue
        condition = stem.split("Rayleigh_")[-1] if task == "RB" else task
        if task == "RB" and condition in old.PILOT + old.EARLY_TEST:
            continue
        pools[condition].extend(g for i in range(f["shape"][0])
                                if (g := f"{stem}-{i:03d}") not in used)
    if task == "RB" and (len(pools) != 26 or min(map(len, pools.values())) < 2):
        raise ValueError("all 26 physical conditions must have at least two trajectories")
    for v in pools.values():
        v.sort(key=priority)
    selected = [pools[c][i] for i in range(64) for c in sorted(pools, key=key)
                if len(pools[c]) > i][:64]
    if len(set(selected)) != 64 or used.intersection(selected):
        raise ValueError("cannot allocate disjoint H7 trajectories")
    return selected


def plan(roots, task):
    if len(roots) != 10:
        raise ValueError("expected ten prior ledgers")
    name = task + ".source.json"
    expected, ids = fresh._plan(roots[:-1], task)
    doc = json.loads((roots[-1]/name).read_bytes())
    test = doc["splits"]["test"]
    expected["splits"]["test"] = test
    archive = roots[-1]/(task + ".test.npz")
    if (doc != expected or test["count"] != 64 or set(test["ranges"]) != set(ids)
            or panels.digest(archive) != test["sha256"]):
        raise ValueError("changed H6 source or test split")
    with np.load(archive, allow_pickle=False) as z:
        if z["group"].tolist() != ids:
            raise ValueError("changed H6 test order")
    used, previous = set(), set()
    for root in roots:
        meta = json.loads((root/name).read_bytes())
        used.update(old._groups(meta))
        for part in meta["splits"].values():
            previous.update(fresh._pins(part.get("ranges", part.get("ranges_sha256", {}))))
    if len(used) != doc["excluded_trajectory_count"] + 64:
        raise ValueError("prior split count mismatch")
    groups = select(task, doc["files"], used)
    fresh.disjoint_ranges(doc, groups, used)
    counts = Counter(g.split("-", 2)[1] if task != "CFD" else "train" for g in groups)
    doc["exclusions"].append(panels.digest(roots[-1]/name))
    doc.update(excluded_trajectory_count=len(used), holdout="H7",
               selection="H7 priority test, validation, train, then evolve-v1 hash within each stratum",
               test_policy="RB round robin by Rayleigh/Prandtl, Acoustic pooled, CFD evolve-v1",
               test_partition="custom holdout from " + ", ".join(
                   f"official {s} ({counts[s]})" for s in ORDER if counts[s]),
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
    check_readings(roots, task, np.stack(x)[:, :, panel.MASK])
    packet = BytesIO()
    np.savez(packet, x=np.stack(x), y=np.stack(y), group=np.asarray(groups))
    bits = packet.getvalue()
    data._save(out/f"{task}.test.npz", bits)
    meta["splits"]["test"] = dict(count=len(groups), sha256=grid._sha(bits), ranges=dict(zip(groups, pins)))
    data._save(out/f"{task}.source.json", (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode())


def check_readings(roots, task, readings):
    """Reject aliases at the actual 75 inputs for every compatible older archive."""
    if readings.shape != (64, 5, 15) or not np.isfinite(readings).all():
        raise ValueError("invalid exterior input")
    def samples(v):
        return {a.astype("<f4").tobytes() for a in v}
    current = samples(readings)
    if len(current) != 64:
        raise ValueError("duplicate H7 exterior")
    for root in roots:
        for s in ("train", "val", "test"):
            path = root/f"{task}.{s}.npz"
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as z:
                if "x" not in z:
                    continue
                x = z["x"]
                if x.shape[1:] == (5, 20, 20) and current.intersection(samples(x[:, :, panel.MASK])):
                    raise ValueError("previously observed exterior")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=10)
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
    print("H7 public", panel.sha(args.public/"manifest.json"))
