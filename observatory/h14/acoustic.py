"""Curate H14 Acoustic. Use from the repository root.

python -Bu -m observatory.h14.acoustic ../work/h14_data/acoustic \
  --source ../work/h13_data/acoustic/fast --work ../work

Without --source, first recreate the H13 fast data in a private subfolder.
Without --work, use published rather than local pre-H13 byte-range ledgers.
Both modes exclude the same trajectories and files. The labels folder, the
private cache and sample metadata belong to the curator, never the learner.
After preparation, optionally audit pressure at frame zero in isolation.
python -Bu -m observatory.h14.acoustic ../work/h14_data/acoustic --initial-only --workers 4

The Well, Polymathic AI, CC BY 4.0, custom selection on the train partition.
https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions
Take 64 SHA-ordered trajectories from fresh chunk 13. Keep H13 development
unchanged except for four early pressure readings. No H13 test trajectory is
used in H14. This checks file and trajectory holdout against recorded history.
It does not establish independence of the simulator's initial conditions.
Inputs contain only external cells. Frames 10,18,26,34 carry pressure only,
with zero padding for the two unavailable velocity channels. Frames 42 to
50 carry pressure and both velocity components. Frames 51 and 52 supply
the hidden pressure response. The main acquisition contract excludes any
early velocity selection. See selection.json for the frame times.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
from observatory.h12 import data as h12
from observatory.h13 import acoustic as a

EXCLUSIONS = "0dab52461268da598ce40069425ddbeccd6c0c9f2e7f777c7400d0277090aa6f"
SELECTION = "d1ce8698d4ae91ea279158c81257e5fb1ae5bfafb9afecbea7144e1be0a56e94"
CLOCKS = "6772a8d32d88a74978955e743c9e878e29acf7f6f2e8bad2d4eeeebf7d215042"
INITIAL = "33334bb21942ab34363136900e30ecdcfae9d42419b82970333e30aaf1708b34"
MANIFESTS = dict(train="1eedd98439e80a9c8faacdaabafc5e89e598a3846cbd786834c92ede4977345e",
                 val="e16534c20d35d29da5fa60071db98e1d5253e85a7a7bf662612dafd91c77e58a",
                 cal="f99b77750980431c789688763d3bd6a772cf92b8a8570209164a8fe73b3aecb9",
                 test="6e871b2a2abc7a8220bfef846a96b94a3a785918017b19c9c12b3b98e9e96fa2")
H13 = dict(train="7a962d970112862abf7c363d56f042f73be399201d32f5d933af25aa1e71e745",
           val="f4349555206989c42220bf6343c443668285105f2dfaa642452c44d6fba0254d",
           cal="8ce9839661d1ba1da407c6ba86be2b19980f1203c007d1a1cbd4357bcfae45b0",
           test="d717780bfab210ade4dd3dc7bed8f306a0973faf9548f3d33904cd7b85f9bff6")
EXTRA = (10, 18, 26, 34)
TIMES = [0.19801980257034302, 0.3564356565475464, 0.5148515105247498, 0.6732673048973083,
         0.8316831588745117, 0.8514851331710815, 0.8712871074676514, 0.8910890817642212,
         0.9108911156654358, 0.9306930899620056, 0.9504950642585754, 0.9702970385551453,
         0.9900990128517151, 1.0099010467529297, 1.0297030210494995]


def exclusions():
    ids, _, _ = a.net.expand("Acoustic", a.net.published()["Acoustic"], a.net.index())
    ids.update(a.net.plan()[0]["Acoustic"]["group"])
    ids.update(h12.plan()[0]["Acoustic"]["group"])
    # Even H13's unused, larger development selection remains off limits.
    ids.update(sum(a.groups("acoustic").values(), []))
    if len(ids) != 1936 or a.net.json_digest(sorted(ids)) != EXCLUSIONS:
        raise ValueError("changed trajectory history")
    return ids


def plan():
    used = exclusions()
    pool = [f"Acoustic-train-acoustic_scattering_inclusions_chunk_13-{i:03d}" for i in range(100)]
    test = sorted(pool, key=lambda g: a.io.digest(("h14-inclusions-v1|" + g).encode()))[:64]
    groups = {k: a.groups("acoustic")[k][:n] for k, n in [("train", 32), ("val", 16), ("cal", 16)]}
    groups["test"] = test
    if ({g.rsplit("-", 1)[0] for g in test} & {g.rsplit("-", 1)[0] for g in used}
            or len(set(sum(groups.values(), []))) != 128):
        raise ValueError("previous file or duplicate group")
    doc = dict(parent=a.FAST, groups=groups, metadata=a.META["acoustic"],
               history=list(range(42, 51)), target=[51, 52],
               channels=["pressure", "velocity_x", "velocity_y"], axes=["x", "y"],
               extra=list(EXTRA), extra_fields=["pressure"], physical_times=TIMES,
               excluded=len(used), excluded_sha256=EXCLUSIONS)
    if a.net.json_digest(doc) != SELECTION:
        raise ValueError("changed selection")
    return doc


def extra_range(g, t):
    if t not in EXTRA:
        raise ValueError("unexpected pressure frame")
    url, start, _, total = a.coordinates("acoustic", g, "p")
    return url, start + (t - 42) * a.FRAME, a.FRAME, total


def extra(folder, g, t):
    path = folder / f"{g}.{t}.npz"
    if path.exists():
        return
    raw = a.net.get(*extra_range(g, t))
    f = np.frombuffer(raw, dtype="<f4").reshape(1, 256, 256)
    if not np.isfinite(f).all():
        raise ValueError("nonfinite frame")
    x = a.crossfield._exterior(f).reshape(20, 20).astype("<f4")
    if x[5:15, 5:15].any() or not np.isfinite(x).all():
        raise ValueError("invalid extra history")
    a.io.save(path, a.io.pack(x=x, sha=a.io.digest(raw), group=g, t=t))


def fingerprints(row):
    return row["query_sha256"], row["pressure7_sha256"], row["t0_fields/pressure"]["sha256"], row["t1_fields/velocity"]["sha256"]


def old_pins(source, work):
    seen = a.prior(work)
    if a.io.digest((source / "selection.json").read_bytes()) != a.FAST:
        raise ValueError("changed H13 fast selection")
    for split, pin in H13.items():
        raw = (source / (split + ".json")).read_bytes()
        if a.io.digest(raw) != pin:
            raise ValueError("changed H13 manifest " + split)
        for row in json.loads(raw)["records"]:
            seen.update(fingerprints(row))
    if work is not None and a.net.json_digest(sorted(seen)) != "de679c9f83b89c75fa92dd6903b401d24a02eba2d0a192091f62173123ed41e7":
        raise ValueError("incomplete local history")
    return seen


def new_window(cache, g):
    pieces, row = [], dict(group=g)
    for c, field in (("p", "t0_fields/pressure"), ("v", "t1_fields/velocity")):
        url, start, length, total = a.coordinates("acoustic", g, c)
        with np.load(cache / (g + "." + c + ".npz"), allow_pickle=False) as z:
            if str(z["group"]) != g:
                raise ValueError("misrouted sample")
            pieces.append(z["x"])
            row.update(url=url, bytes=total)
            row[field] = dict(start=start, size=length, sha256=str(z["sha"]))
            if c == "p":
                y = z["y"]
                row["pressure7_sha256"] = str(z["overlap"])
    x = np.concatenate(pieces, axis=1)
    row["query_sha256"] = a.io.digest(x.tobytes())
    return x, y, row


def add_unique(seen, *pins):
    for key in pins:
        if len(key) != 64 or key in seen:
            raise ValueError("duplicate or malformed fingerprint")
        seen.add(key)


def assemble(root, source, split, groups, seen):
    cache = root / "private"
    n = len(groups)
    if split == "test":
        rows = [new_window(cache, g) for g in groups]
        recent, y, records = zip(*rows)
        recent, y = np.stack(recent), np.stack(y)
        for row in records:
            add_unique(seen, *fingerprints(row))
    else:
        if not a.check_existing(source, split, groups):
            raise ValueError("missing development archive")
        records = json.loads((source / (split + ".json")).read_bytes())["records"]
        with np.load(source / (split + ".npz"), allow_pickle=False) as z:
            if z["group"].tolist() != groups or z["block"].tolist() != groups:
                raise ValueError("changed development order")
            recent, y = z["x"], z["y"]
    x = np.zeros((n, 13, 3, 20, 20), dtype="<f4")
    x[:, 4:] = recent
    for i, (g, row) in enumerate(zip(groups, records)):
        if row["group"] != g or row["query_sha256"] != a.io.digest(recent[i].tobytes()):
            raise ValueError("unexpected recent input")
        row["recent_sha256"] = row.pop("query_sha256")
        row["extra"] = []
        for j, t in enumerate(EXTRA):
            url, start, length, total = extra_range(g, t)
            with np.load(cache / f"{g}.{t}.npz", allow_pickle=False) as z:
                if (str(z["group"]) != g or int(z["t"]) != t or row["url"] != url
                        or row["bytes"] != total or z["x"].shape != (20, 20)):
                    raise ValueError("misrouted extra range")
                sha = str(z["sha"])
                add_unique(seen, sha)
                x[i, j, 0] = z["x"]
                row["extra"].append(dict(frame=t, start=start, size=length, sha256=sha))
        row["query_sha256"] = a.io.digest(x[i].tobytes())
        add_unique(seen, row["query_sha256"])
    if (x[:, :, :, 5:15, 5:15].any() or x[:, :4, 1:].any()
            or recent.shape != (n, 9, 3, 20, 20) or recent.dtype != "<f4"
            or y.shape != (n, 2, 100) or y.dtype != "<f4"
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("invalid projected arrays")
    payload = dict(x=x, group=np.asarray(groups), block=np.asarray(groups))
    files = {}
    if split == "test":
        labels = a.io.pack(y=y, group=np.asarray(groups))
        a.io.save(root / "labels/test.npz", labels)
        files["labels/test.npz"] = a.io.digest(labels)
    else:
        payload["y"] = y
    archive = a.io.pack(**payload)
    a.io.save(root / (split + ".npz"), archive)
    files[split + ".npz"] = a.io.digest(archive)
    ledger = dict(files=files, records=records, selection=SELECTION)
    a.io.json_save(root / (split + ".json"), ledger)
    print("Acoustic", split, a.net.json_digest(ledger), flush=True)


def run(root, source=None, work=None, workers=8, offline=False):
    doc = plan()
    a.io.json_save(root / "selection.json", doc)
    splits = doc["groups"]
    if source is None:
        base = root / "private/h13"
        a.plan(base, "acoustic")
        a.retrieve(base, "acoustic", workers, work, fast=True, offline=offline)
        source = base / "fast"
    seen = old_pins(source, work)
    print("Acoustic", len(seen), "historical fingerprints", flush=True)
    url = a.coordinates("acoustic", splits["test"][0], "p")[0]
    if not offline:
        clocks = a.verify("acoustic", url)
        if clocks != TIMES[4:]:
            raise ValueError("changed frame times")
        a.io.json_save(root / "clocks.json", {url: clocks})
    if a.io.digest((root / "clocks.json").read_bytes()) != CLOCKS:
        raise ValueError("changed metadata")
    cache = root / "private"
    with ThreadPoolExecutor(workers) as pool:
        start = time.monotonic()
        for split in ("test", "train", "val", "cal"):
            groups = splits[split]
            if not offline:
                jobs = ([pool.submit(a.transfer, cache, "acoustic", g, c)
                         for g in groups for c in ("p", "v")] if split == "test" else [])
                jobs += [pool.submit(extra, cache, g, t) for g in groups for t in EXTRA]
                for j, future in enumerate(as_completed(jobs), 1):
                    future.result()
                    if j % 32 == 0:
                        print(split, j, "of", len(jobs), "ranges", round(time.monotonic()-start), "s", flush=True)
            assemble(root, source, split, groups, seen)
            if a.io.digest((root / (split + ".json")).read_bytes()) != MANIFESTS[split]:
                raise ValueError("changed H14 acoustic ranges or projections " + split)


def initial_one(root, g):
    """Audit initial pressure without exposing frame zero to any learner."""
    url, start, _, total = a.coordinates("acoustic", g, "p")
    start -= 42 * a.FRAME
    path = root / "initial" / (g + ".npz")
    if not path.exists():
        raw = a.net.get(url, start, a.FRAME, total)
        native = np.frombuffer(raw, dtype="<f4").reshape(256, 256)
        pooled = native.reshape(64, 4, 64, 4).mean((1, 3), dtype=float)
        v = (pooled - pooled.mean()).ravel()
        if not np.isfinite(v).all() or not np.linalg.norm(v) > 0:
            raise ValueError("invalid initial pressure")
        a.io.save(path, a.io.pack(group=g, start=start, sha256=a.io.digest(raw),
                                  vector=v/np.linalg.norm(v)))
    with np.load(path, allow_pickle=False) as z:
        v = z["vector"]
        if (str(z["group"]) != g or int(z["start"]) != start or v.shape != (4096,)
                or not np.isclose(np.linalg.norm(v), 1.0)):
            raise ValueError("incorrect initial audit cache")
        return v, dict(group=g, start=start, sha256=str(z["sha256"]))


def initial_report(vectors, records, n):
    gram = vectors @ vectors.T
    # Use 0.999 only as a diagnostic threshold for near duplicates.
    # No filtering or redesign of the acquisition policy uses this audit.
    test = gram[n:, n:][np.triu_indices(len(records)-n, k=1)]
    cross = gram[n:, :n]
    return dict(
        method="Frame 0 pressure, 4 by 4 block means, subtract mean, unit L2. "
               "Report cosine >= 0.999 and exact raw matches. No learner access.",
        total_unique_raw=len(set(r["sha256"] for r in records)),
        test_unique_raw=len(set(r["sha256"] for r in records[n:])),
        test_raw_shared=len(set(r["sha256"] for r in records[:n])
                           & set(r["sha256"] for r in records[n:])),
        test_pairs_near=int(np.sum(test >= .999)),
        test_close_to_development=int(np.sum((cross >= .999).any(1))),
        maximum_test_cosine=round(float(test.max()), 9),
        maximum_with_development=round(float(cross.max()), 9),
        records=records)


def initial_audit(root, workers=4):
    doc = plan()
    if a.io.digest((root / "selection.json").read_bytes()) != SELECTION:
        raise ValueError("changed selection")
    ids = sum(doc["groups"].values(), [])
    with ThreadPoolExecutor(workers) as pool:
        v, rows = zip(*pool.map(lambda g: initial_one(root, g), ids))
    if a.net.json_digest(rows) != INITIAL:
        raise ValueError("changed initial pressure history")
    report = initial_report(np.stack(v), rows, len(ids) - len(doc["groups"]["test"]))
    a.io.json_save(root / "initial.json", report)
    print("Acoustic initial audit", {k: v for k, v in report.items() if k != "records"})
    print("records", a.net.json_digest(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path, help="H13 fast acoustic directory")
    parser.add_argument("--work", type=Path, help="historical byte-range ledgers")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--offline", action="store_true", help="rebuild from the private range cache")
    parser.add_argument("--initial-only", action="store_true", help="audit initial pressures separately")
    args = parser.parse_args()
    if args.initial_only:
        if args.offline:
            parser.error("--initial-only requires access to the initial fields")
        initial_audit(args.root, args.workers)
    else:
        run(args.root, source=args.source, work=args.work, workers=args.workers, offline=args.offline)
