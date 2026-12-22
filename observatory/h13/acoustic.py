"""The Well acoustic scattering panels, Polymathic AI, CC BY 4.0.

python -Bu -m observatory.h13.acoustic DEST --fast --workers 7
python -Bu -m observatory.h13.acoustic DEST --panel acoustic --split train val cal test

The source is https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions
and the optional geometry test is https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze.
Both use custom draws from the public train partition. All files are outside
the H12 and earlier range inventory. This establishes fresh trajectories
under the recorded history only. No claim of fresh equations or independent
random initializations is implied. The IDs are ordered by SHA-256 within
each file. For Inclusions, chunks 9 and 10 contribute 96 training records
each, chunk 11 supplies 48 validation and 48 calibration, and chunk 12
supplies all 64 test trajectories. The fast panel uses the first 32/16/16
development IDs and the same ordered test set. Never use one as independent
confirmation of the other. The optional Maze test uses two other files.

Observation frames are 42 through 50 for Inclusions and 46 through 54
for Maze. Pressure at the following two frames on the hidden 10x10 region
is the response. Array positions refer to zero-based frames. Read clocks.json
for physical times. Each field is pooled over the same disjoint cells as H12.
Each raw request is pinned by URL, start, byte count and SHA-256 in the
per-split JSON file. pressure7_sha256 covers the last five pressure histories
and two responses for comparison with prior seven-frame records.

Each query history is masked before projection. The two measured velocity
components follow the HDF5 spatial axes (x, y), hence array row, column.
The acquisition simulator chooses 75 individual scalars from the three
channels. A full vector uses two reads. Only the simulator sees full x.
Never stage the curator directory, caches or labels in a model workspace.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import h5py
import numpy as np
from ident import panels, crossfield
from observatory import data as io
from observatory.h11 import data as net

REV = "c17cd1d16fd351594ccea628e575650b404c4a91"
URL = "https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions/resolve/" + REV
META = {
    "acoustic": dict(prefix=URL+"/data/train/acoustic_scattering_inclusions_chunk_",
                     size=8111783936, frames=102, start=42, velocity=2759852032,
                     header="466e4e9cff1496ea644e9661edeb26d6462e63d2588292d6f1383c3bb97184cc",
                     dimensions="ad15f733997119f80fc564de9bc14aff5710fd9efef316cd75df9cf61f4e1ce5"),
    "maze": dict(prefix=net.maze.PREFIX.replace("/test/", "/train/"),
                 size=15980298240, frames=202, start=46, velocity=5385486336,
                 header=net.MAZE_HEADER,
                 dimensions="479f13b96fb4f2794fcee4d1cde4d3b4270a2151ced609c45233290e9ad2936c"),
}
FRAME = 256*256*4
PRESSURE = 50331648


def groups(panel):
    def draw(chunk):
        prefix = ("Acoustic-train-acoustic_scattering_inclusions_chunk_" if panel == "acoustic"
                  else "Maze-train-chunk_")
        return sorted((f"{prefix}{chunk}-{j:03d}" for j in range(100)),
                      key=lambda g: io.digest(("h13-well-v1|" + g).encode()))
    if panel == "maze":
        return {"test": draw(1)[:32] + draw(2)[:32]}
    val = draw(11)
    return {"train": draw(9)[:96] + draw(10)[:96], "val": val[:48],
            "cal": val[48:96], "test": draw(12)[:64]}


def coordinates(panel, g, channel):
    spec = META[panel]
    stem, index = g.rsplit("-", 1)
    url = spec["prefix"] + stem.rsplit("_", 1)[1] + ".hdf5"
    frame = int(index) * spec["frames"] + spec["start"]
    start, length = ((PRESSURE + frame*FRAME, 11*FRAME) if channel == "p"
                     else (spec["velocity"] + frame*2*FRAME, 18*FRAME))
    if start + length > spec["size"] or not 0 <= int(index) < 100:
        raise ValueError("invalid range")
    return url, start, length, spec["size"]


def plan(root, panel):
    spec, splits = META[panel], groups(panel)
    all_ids = sum(splits.values(), [])
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("duplicate ID")
    rows = dict(groups=splits, metadata=spec, pressure_offset=PRESSURE,
                history=list(range(spec["start"], spec["start"]+9)),
                target=list(range(spec["start"]+9, spec["start"]+11)),
                channels=["pressure", "velocity_x", "velocity_y"], axes=["x", "y"])
    if net.json_digest(rows) != SELECTION[panel]:
        raise ValueError("changed trajectory draw")
    io.json_save(root/"selection.json", rows)
    print(panel, "selection", net.json_digest(rows), flush=True)
    return splits


def verify(panel, url):
    spec = META[panel]
    raw = net.get(url, 0, 65536, spec["size"])
    block = net.get(url, 8388608, 16384, spec["size"])
    if io.digest(raw) != spec["header"] or io.digest(block) != spec["dimensions"]:
        raise ValueError("changed field definitions " + url)
    with h5py.File(net.maze._Header(raw.ljust(8388608, b"\0")+block, spec["size"]), "r") as h:
        if list(h["dimensions"].attrs["spatial_dims"]) != ["x", "y"]:
            raise ValueError("axis order")
        shape = (100, spec["frames"], 256, 256)
        for field, extent, offset in [("t0_fields/pressure", shape, PRESSURE),
                                      ("t1_fields/velocity", shape+(2,), spec["velocity"])]:
            a = h[field]
            if (a.shape != extent or a.dtype.str != "<f4" or a.chunks or a.compression
                    or a.id.get_offset() != offset):
                raise ValueError("wrong HDF5 layout")
        return list(map(float, h["dimensions/time"][spec["start"]:spec["start"]+11]))


def transfer(folder, panel, g, channel):
    path = folder / (g+"."+channel+".npz")
    if path.exists():
        return
    raw = net.get(*coordinates(panel, g, channel))
    field = np.frombuffer(raw, dtype="<f4")
    if not np.isfinite(field).all():
        raise ValueError("nonfinite native frame")
    if channel == "p":
        field = field.reshape(11, 256, 256)
        x = crossfield._exterior(field[:9])[:, None]
        y = panels.coarsen(field[9:])[:, panels.CORE].astype("<f4")
        old = io.digest(raw[4*FRAME:])
        data = dict(y=y, overlap=old)
    else:
        field = field.reshape(9, 256, 256, 2).transpose(0, 3, 1, 2)
        x = crossfield._exterior(field.reshape(18, 256, 256)).reshape(9, 2, 20, 20)
        data = {}
    x = x.astype("<f4")
    if x[:, :, 5:15, 5:15].any() or not np.isfinite(x).all():
        raise ValueError("invalid projected measurement")
    io.save(path, io.pack(x=x, sha=io.digest(raw), group=g, **data))


def retrieve(root, panel, workers, work=None, selected=None, fast=False, offline=False):
    splits = fast_plan(root) if fast else plan(root, panel)
    dest = root / "fast" if fast else root
    splits = {k: v for k, v in splits.items()
              if (selected is None or k in selected) and not check_existing(dest, k, v)}
    if not splits:
        return
    all_groups = sum(groups(panel).values(), [])
    urls = sorted({coordinates(panel, g, "p")[0] for g in all_groups})
    cache = root / "private"
    with ThreadPoolExecutor(workers) as pool:
        expected = json.loads((root / "clocks.json").read_bytes()) if offline else {}
        clocks = ([expected[url] for url in urls] if offline
                  else list(pool.map(lambda url: verify(panel, url), urls)))
        if any(clock != clocks[0] for clock in clocks) or len(clocks[0]) != 11:
            raise ValueError("inconsistent time axis")
        if not offline:
            io.json_save(root/"clocks.json", dict(zip(urls, clocks)))
        print(panel, "verified", len(urls), "HDF5 layouts and clocks", flush=True)
        start = time.monotonic()
        for split, group_ids in splits.items():
            jobs = [] if offline else [pool.submit(transfer, cache, panel, g, c)
                                       for g in group_ids for c in ("p", "v")]
            for count, future in enumerate(as_completed(jobs), 1):
                future.result()
                if count % 32 == 0:
                    print(panel, split, count, "of", len(jobs), "ranges",
                          round(time.monotonic()-start), "s", flush=True)
            assemble(root, panel, split, work, fast=fast)


SELECTION = {
    "acoustic": "d4c90c957a2dc66a30e24e9013a858ea9abd1c115b2226514a6f49806bff51ab",
    "maze": "29024813c4f6eb6cc18300004ecd373eef31d5ec87a8626d2227c32dd916f61d",
}
FAST = "ecea4f53b847ab8a6a81e3fbb5f22c0f850a9539410a8920d0ecf71e6f90f70d"


def fast_plan(root):
    ids = groups("acoustic")
    splits = {s: ids[s][:n] for s, n in (("test", 64), ("train", 32), ("val", 16), ("cal", 16))}
    doc = dict(parent=SELECTION["acoustic"], groups=splits)
    if net.json_digest(doc) != FAST:
        raise ValueError("changed fast draw")
    io.json_save(root / "fast/selection.json", doc)
    return splits


def prior(work=None):
    """Build the union of prior IDs and all available pressure-window checksums."""
    from observatory.h12 import data as old
    s, _, pins = old.plan(work, Path("../outputs/ident/external"))
    s11 = net.plan()[0]
    idx, published = net.index(), net.published()
    if work is not None:
        raw = (work / "h12_data/lineage.json").read_bytes()
        if io.digest(raw) != old.LINEAGE:
            raise ValueError("modified H12 history")
        for records in json.loads(raw)["records"].values():
            pins.update(item["sha256"] for item in records)
        if len(pins) != 8606:
            raise ValueError("incomplete prior hash collection")
    for panel, task in (("acoustic", "Acoustic"), ("maze", "Maze")):
        ids, _, _ = net.expand(task, published[task], idx)
        ids.update(s11[task]["group"])
        ids.update(s[task]["group"])
        chunks = {g.rsplit("-", 1)[0] for g in ids}
        new = sum(groups(panel).values(), [])
        if len(ids) != {"Acoustic": 1584, "Maze": 320}[task] or ids.intersection(new):
            raise ValueError("previous trajectory")
        if chunks.intersection(g.rsplit("-", 1)[0] for g in new):
            raise ValueError("previous file")
    return pins


def assemble(root, panel, split, work=None, fast=False):
    ids = (fast_plan(root) if fast else groups(panel))[split]
    if io.digest((root / "selection.json").read_bytes()) != SELECTION[panel]:
        raise ValueError("changed selection")
    cache = root / "private"
    if fast:
        root = root / "fast"
    seen = prior(work)
    for part in groups(panel):
        path = root / (part+".json")
        if part != split and path.exists():
            for row in json.loads(path.read_bytes())["records"]:
                seen.update((row["query_sha256"], row["pressure7_sha256"],
                             row["t0_fields/pressure"]["sha256"], row["t1_fields/velocity"]["sha256"]))
    records, xs, ys, files = [], [], [], {}
    for g in ids:
        pieces, row = [], {"group": g}
        for c, field in (("p", "t0_fields/pressure"), ("v", "t1_fields/velocity")):
            url, start, length, total = coordinates(panel, g, c)
            with np.load(cache / (g+"."+c+".npz"), allow_pickle=False) as z:
                if str(z["group"]) != g:
                    raise ValueError("misrouted sample")
                pieces.append(z["x"])
                row.update(url=url, bytes=total)
                row[field] = dict(start=start, size=length, sha256=str(z["sha"]))
                if c == "p":
                    ys.append(z["y"])
                    row["pressure7_sha256"] = str(z["overlap"])
        x = np.concatenate(pieces, axis=1)
        row["query_sha256"] = io.digest(x.tobytes())
        for key in (row["query_sha256"], row["pressure7_sha256"],
                    row["t0_fields/pressure"]["sha256"], row["t1_fields/velocity"]["sha256"]):
            if key in seen or len(key) != 64:
                raise ValueError("duplicate or malformed raw or projected range " + g)
            seen.add(key)
        records.append(row)
        xs.append(x)
    x, y = np.stack(xs), np.stack(ys)
    if (x.shape != (len(ids), 9, 3, 20, 20) or y.shape != (len(ids), 2, 100)
            or x.dtype != "<f4" or y.dtype != "<f4" or x[:, :, :, 5:15, 5:15].any()
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("bad projection")
    payload = dict(x=x, group=np.asarray(ids), block=np.asarray(ids))
    if split == "test":
        labels = io.pack(y=y, group=np.asarray(ids))
        io.save(root / "labels/test.npz", labels)
        files["labels/test.npz"] = io.digest(labels)
    else:
        payload["y"] = y
    archive = io.pack(**payload)
    io.save(root / (split+".npz"), archive)
    files[split+".npz"] = io.digest(archive)
    lineage = dict(files=files, records=records)
    io.json_save(root / (split+".json"), lineage)
    print(panel, split, net.json_digest(lineage), flush=True)
    if not fast:
        for g in ids:
            for c in ("p", "v"):
                (cache / (g+"."+c+".npz")).unlink()


def check_existing(root, split, ids):
    f = root / (split + ".json")
    if not f.exists():
        return False
    data = json.loads(f.read_bytes())
    if [row["group"] for row in data["records"]] != ids:
        raise ValueError("incorrect split")
    required = {split+".npz"} | ({"labels/test.npz"} if split == "test" else set())
    if set(data["files"]) != required:
        raise ValueError("incorrect archive set")
    for name, pin in data["files"].items():
        if name not in (split+".npz", "labels/test.npz") or io.digest((root/name).read_bytes()) != pin:
            raise ValueError("archive integrity failed")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="parent of acoustic and maze directories")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--panel", choices=tuple(META), nargs="+", default=list(META))
    parser.add_argument("--split", choices=("train", "val", "cal", "test"), nargs="+")
    parser.add_argument("--work", type=Path, help="audit original history including H12 range hashes")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--fast", action="store_true", help="32/16/16 prefixes and the same 64 test IDs")
    parser.add_argument("--offline", action="store_true", help="assemble from a complete private cache")
    args = parser.parse_args()
    if args.fast:
        args.panel = ["acoustic"]
    prior(args.work)
    for panel in args.panel:
        plan(args.root/panel, panel)
        if args.fast:
            fast_plan(args.root/panel)
    if not args.plan_only:
        for panel in args.panel:
            retrieve(args.root/panel, panel, args.workers, args.work, args.split, args.fast, args.offline)


if __name__ == "__main__":
    main()
