"""H12 trajectory-level holdout. The RB parameter groups were seen previously."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from observatory.h11 import data as prev
from observatory.h11.data import h10, legacy, disjoint_ranges, json_digest, maze_range

H11_HASHES = "bcd56b24d7a50362c073513b3b2d1b7bb6b164c84a48cb53ccaaf1f879774ffe"
SELECTION = "db40be466cee3817f05631c606a30098101c37bc49d6d8c6135916604c27d5c4"
QUERIES = "f114fc44af496161f493839b69fdec0dacedbe30621a498c37adf878139df7e2"
LABELS = "8f7598165c844af03a4935f340d23c3593ab246fb4e419c6e2b589cf673f0b9c"
LINEAGE = "d7fbbc395b0896ae5222dd568e18a9bdc21a865ef65a8458d4fe2a2e9544ac4e"
COUNTS = dict.fromkeys(h10.ALL, 64)
EXCLUDED = {"Acoustic": 1520, "CFD": 2224, "RB": 1613, "Maze": 256}
AVAILABLE = {"Acoustic": 80, "CFD": 7776, "RB": 137, "Maze": 144}
RB_CASES = ("1e7_Prandtl_2", "1e7_Prandtl_5e-1", "1e8_Prandtl_2",
            "1e8_Prandtl_5e-1", "1e8_Prandtl_1")
# These additional metadata inventories concern earlier, separate RB projects.
EARLIER = {
    "well-rb-pilot/manifest.json": "2a200cdbe64df369dc045cf1f98211306447c360bb492f81501c56d9d9174735",
    "rb-panel/manifest.json": "df7cada4177baddc7571876f7ba860e9ea28aed0b54b46822d09c9fac20a371b",
    "oral2/rb/all2/manifest-all.json": "eb47e0ac090ad1c03801d46deaad707d2cdcc8745ef4fa8ea06335585e3522ef",
    "oral2/rb/fresh/manifest.json": "206ebd2233fecd7d65b2f54f2ab5a9f418d60ebe9bc4ce201e99b5ccc344cac1",
    "oral2/rb/phase2-unseen/protocol.json": "cf7193bd2302237ca9041dd86914b0018e52746ec209d0f6c854fc9a71e053a6",
}


def order(s):
    return h10.digest(("h12-v1|" + s).encode())


def reuse_exclusions(t, meta, old):
    excluded = set(old)
    if t == "RB":
        # Do not reuse ANY trajectory of the early train files, even if an
        # earlier evaluation used a different field or different time window.
        keep = {"RB-train-rayleigh_benard_Rayleigh_" + k for k in RB_CASES}
        for stem, f in meta["files"].items():
            if stem not in keep:
                excluded.update(f"{stem}-{i:03d}" for i in range(f["shape"][0]))
    if len(excluded) != EXCLUDED[t]:
        raise ValueError("historical ID count " + t)
    return excluded


def choose(t, meta, old):
    pools = defaultdict(list)
    if t == "Maze":
        for j in (16, 17):
            for i in range(prev.maze.SHAPE[0]):
                g = f"Maze-valid-chunk_{j}-{i:03d}"
                if g not in old:
                    pools[f"chunk_{j}"].append(g)
    else:
        for stem, f in meta["files"].items():
            for i in range(f["shape"][0]):
                g = f"CFD-{i:05d}" if t == "CFD" else f"{stem}-{i:03d}"
                if g not in old:
                    pools[stem].append(g)
    rows = [sorted(pools[k], key=order) for k in sorted(pools, key=order)]
    if sum(map(len, rows)) != AVAILABLE[t]:
        raise ValueError("eligible pool changed " + t)
    ids = [pool[j] for j in range(max(map(len, rows))) for pool in rows if j < len(pool)]
    selected = ids[:COUNTS[t]]
    split = "valid" if t == "Maze" else "train"
    if (len(set(selected)) != COUNTS[t] or old.intersection(selected)
            or any(prev.origin(t, g) != split for g in selected)):
        raise ValueError("bad trajectory selection " + t)
    if t == "Maze":
        windows = sorted(maze_range(g)[:3] for g in [*old, *selected])
        for (a, start, size), (b, following, _) in zip(windows, windows[1:]):
            if a == b and start + size > following:
                raise ValueError("Maze window overlap")
    else:
        if any(g.rsplit("-", 1)[0] not in meta["files"] for g in old):
            raise ValueError("missing history metadata")
        disjoint_ranges(meta, selected, old)
    return selected


def check_earlier_rb(work):
    """Check cross-project provenance even when mirrors or fields differ."""
    files = set()
    for path, expected in EARLIER.items():
        raw = (work / path).read_bytes()
        if h10.digest(raw) != expected:
            raise ValueError("changed RB metadata " + path)
        data = json.loads(raw)
        if path.endswith("protocol.json"):
            urls = [data["source"]]
        elif isinstance(data, list):
            urls = [r["url"] for r in data]
        elif "files" in data:
            urls = [r["source"] for r in data["files"]]
        else:
            urls = [r["url"] for r in data.get("groups", data.get("splits"))]
        files.update(u.rsplit("/data/", 1)[1] for u in urls)
    for key in RB_CASES:
        file = "rayleigh_benard_Rayleigh_" + key + ".hdf5"
        if "train/" + file in files or "test/" + file not in files:
            raise ValueError("unexpected early use of RB file " + key)


def history(work, old_plan):
    raw = Path(__file__).with_name("h11_hashes.json").read_bytes().replace(b"\r\n", b"\n")
    if h10.digest(raw) != H11_HASHES:
        raise ValueError("changed H11 hashes")
    hashes = json.loads(raw)
    if work is not None:
        check_earlier_rb(work)
        ledger = (work / "h11_data/lineage.json").read_bytes()
        if h10.digest(ledger) != prev.LINEAGE:
            raise ValueError("changed H11 inventory")
        records = json.loads(ledger)["records"]
        for t, info in old_plan.items():
            if ([r["group"] for r in records[t]] != info["group"]
                    or [r["sha256"] for r in records[t]] != hashes[t]):
                raise ValueError("different H11 draw " + t)
    pins = {pin for t in h10.ALL for pin in hashes[t]}
    if len(pins) != 206:
        raise ValueError("incomplete H11 archive")
    return pins


def plan(work=None, ident=None):
    past, meta, seen = prev.plan(work, ident)
    seen.update(history(work, past))
    if len(seen) != (8350 if work is not None else 1182):
        raise ValueError("incomplete historical hash check")
    idx, prior = prev.index(), prev.published()
    selection = {}
    for t, item in past.items():
        used, _, _ = prev.expand(t, prior[t], idx)
        used.update(item["group"])
        old = reuse_exclusions(t, meta[t], used)
        ids = choose(t, meta[t], old)
        ledgers = item["earlier_ledgers"] + [prev.SELECTION, prev.LINEAGE]
        if t == "RB":
            ledgers += list(EARLIER.values())
        selection[t] = dict(group=ids, block=h10.blocks(t, ids),
                            partition=[prev.origin(t, g) for g in ids],
                            known_ids=len(used), excluded=len(old), eligible=AVAILABLE[t],
                            exclusions_sha256=h10.digest(("\n".join(sorted(old))+"\n").encode()),
                            earlier_ledgers=ledgers, observed=item["observed"], target=item["target"])
    if json_digest(selection) != SELECTION:
        raise ValueError("changed selection")
    return selection, meta, seen


def fetch(selection, meta, seen, out, workers):
    if json_digest(selection) != SELECTION or h10.digest((out / "selection.json").read_bytes()) != SELECTION:
        raise ValueError("H12 selection changed")
    if any((out / k / (t + ".test.npz")).exists() for k in ("queries", "labels") for t in h10.ALL):
        raise ValueError("use a clean export directory")
    samples = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(prev.check_header, sorted({maze_range(g)[0] for g in selection["Maze"]["group"]})))
        jobs = {pool.submit(prev.clip, t, meta[t], g): g for t, item in selection.items() for g in item["group"]}
        for future in as_completed(jobs):
            x, y, entry = future.result()
            if entry["group"] != jobs[future] or entry["sha256"] in seen:
                raise ValueError("duplicate or misrouted raw clip " + jobs[future])
            seen.add(entry["sha256"])
            samples[jobs[future]] = (x, y, entry)
            if len(samples) % 16 == 0:
                print(len(samples), "/", len(jobs), flush=True)
    manifests = {"queries": {}, "labels": {}}
    products = {}
    lineage = dict(selection_sha256=SELECTION, source_sha256=h10.SOURCE_SHA256,
                   maze_header=prev.MAZE_HEADER, records={})
    for t, item in selection.items():
        groups = item["group"]
        xx, yy, records = zip(*(samples[g] for g in groups))
        x, y = np.stack(xx), np.stack(yy)
        if (x.shape != (COUNTS[t], 5, 20, 20) or y.shape != (COUNTS[t], 2, 100)
                or len({h10.digest(v.tobytes()) for v in xx}) != COUNTS[t]):
            raise ValueError("bad shape or duplicate query " + t)
        name = t + ".test.npz"
        lineage["records"][t] = records
        for stage, key, values in (("queries", "x", x), ("labels", "y", y)):
            bits = h10.pack(**{key: values}, group=np.asarray(groups))
            products[out / stage / name] = bits
            manifests[stage][name] = h10.entry(t, groups, bits)
    for stage, doc in manifests.items():
        lineage[stage + "_sha256"] = json_digest(doc)
    if (lineage["queries_sha256"] != QUERIES or lineage["labels_sha256"] != LABELS
            or json_digest(lineage) != LINEAGE):
        raise ValueError("range or projected archive hash changed")
    for path, bits in products.items():
        h10.save(path, bits)
    for stage, doc in manifests.items():
        h10.json_save(out / stage / "manifest.json", doc)
        print(stage, lineage[stage + "_sha256"], flush=True)
    h10.json_save(out / "lineage.json", lineage)
    print("lineage", json_digest(lineage), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, help="reuse the H10 or H11 source/ directory")
    parser.add_argument("--work", type=Path, help="curator only, audit original archives")
    parser.add_argument("--ident", type=Path, default=Path("../outputs/ident/external"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    selection, meta, seen = plan(args.work, args.ident)
    h10.json_save(args.out / "selection.json", selection)
    print("H12 selection", SELECTION, flush=True)
    if args.plan_only:
        return
    if args.source:
        prev.copy_development(args.source, args.out)
    elif args.work:
        prev.copy_development(args.work / "h11_data/source", args.out)
    else:
        with TemporaryDirectory() as temp:
            prev.replay_source(Path(temp), workers=args.workers, source_only=True)
            prev.copy_development(Path(temp) / "source", args.out)
    fetch(selection, meta, seen, args.out, args.workers)


if __name__ == "__main__":
    main()
