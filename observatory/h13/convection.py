"""Build H13 buoyancy and two native velocity channels from The Well.

python -Bu -m observatory.h13.convection ../work/h13_data/convection --fast

Omit --fast to replay the larger development split. Both share a
curator-only checkpoint folder. Never stage tmp, labels, clocks or
sample IDs as model features.

Official training trajectories only. Test uses 64 previously unused
IDs and five parameter conditions held out from H13 development.
All non-test IDs are deliberately reused from historical experiments.
The public HDF5 has native (x,y) axes, here (row,column). Channels are
buoyancy, velocity along row, velocity along column, in simulation units.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np

from observatory.h12 import data as history
from observatory.h11 import data as prev
from observatory import data as io
from ident import panels, crossfield

COUNTS = dict(train=192, val=48, cal=48, test=64)
FAST = dict(test=64, train=32, val=16, cal=16)
START = 92
FRAME = 512*128*4
CHANNELS = ("t0_fields/buoyancy", "t1_fields/velocity")
SHAPES = ((40, 200, 512, 128), (40, 200, 512, 128, 2))
OFFSETS = (16777216, 4211081216)
REVISION = "10e143ebedae8a9b1c699b95d5b1eb8feaae09b5"
PINS = dict(selection="884a9556e64434746b4cd4bdce21602a5ed9676a92066913826a9c6d45115871",
            fast="bce3392971168e0ef9a2430310e44bee3fbfb8fd13582fffea14f8af4f31a5aa",
            headers="9552b9b412e4b194ee03b76197f7c94451a8e09cabaaeca65ac8138158e4cb23",
            clocks="b8ae2a49464137e0cb31cf54c3fbfa7ed999c54a04f47152710411c5fbdc1f26")


def _pinned(path, data, pin):
    if prev.json_digest(data) != PINS[pin]:
        raise ValueError("changed RB "+pin)
    io.json_save(path, data)


def _order(g):
    return io.digest(("h13-rb-v1|"+g).encode())


def _roundrobin(pools):
    keys = sorted(pools, key=_order)
    return [pools[k][i] for i in range(40) for k in keys if i < len(pools[k])]


def _reuse(selection):
    h12, docs, _ = history.plan()
    old, _, _ = prev.expand("RB", prev.published()["RB"], prev.index())
    prior = dict(through_h10=old, h11_test=set(prev.plan()[0]["RB"]["group"]),
                 h12_test=set(h12["RB"]["group"]))
    prior.update({"h10_"+name:{g for g, _ in rows}
                  for name, rows in docs["RB"]["records"].items()})
    records = {name:[dict(group=g, prior=[k for k, ids in prior.items() if g in ids])
                     for g in groups] for name, groups in selection["group"].items()}
    if any(item["prior"] for item in records["test"]):
        raise ValueError("reused RB target")
    return dict(selection=prev.json_digest(selection), h10=prev.H10_INDEX,
                h11=prev.SELECTION, h12=history.SELECTION, records=records)


def plan():
    h12, docs, _ = history.plan()
    h11 = prev.plan()[0]
    old, _, meta = prev.expand("RB", prev.published()["RB"], prev.index())
    old.update(h11["RB"]["group"])
    used = history.reuse_exclusions("RB", meta, old.copy()) | set(h12["RB"]["group"])
    if len(used) != 1677 or docs["RB"]["revision"] != REVISION:
        raise ValueError("different historical exclusions")
    groups = {}
    files = {}
    for k, f in docs["RB"]["files"].items():
        if not k.startswith("RB-train-"):
            continue
        block = k.split("Rayleigh_")[-1]
        if block in history.legacy.PILOT and block not in history.RB_CASES:
            continue
        files[k] = f
        groups[block] = sorted((f"{k}-{i:03d}" for i in range(40)), key=_order)
    dev = {k:v for k,v in groups.items() if k not in history.RB_CASES}
    test = {k:[g for g in v if g not in used] for k,v in groups.items() if k in history.RB_CASES}
    if len(dev) != 26 or len(test) != 5 or sum(map(len,test.values())) != 73:
        raise ValueError("wrong eligible population")
    order = _roundrobin(dev)
    if not set(order).issubset(old):
        raise ValueError("unexpected development history")
    parts = dict(train=order[:192], val=order[192:240], cal=order[240:288],
                 test=_roundrobin(test)[:64])
    if (len(set().union(*parts.values())) != sum(COUNTS.values())
            or set(parts["test"]) & used):
        raise ValueError("overlapping trajectories")
    return dict(revision=REVISION, group=parts, h12_selection=history.SELECTION,
                prior_exclusions_sha256=io.digest(("\n".join(sorted(used))+"\n").encode()),
                previous_ids=1677, eligible_test_ids=73, reused_ids=288,
                frames=list(range(START, START+9)), targets=[101, 102],
                development_conditions=sorted(dev), test_conditions=sorted(test)), files


def _header(root, stem, f):
    p = root/"headers"/(stem+".bin")
    if not p.exists():
        io.save(p, prev.get(f["url"], 0, 65536, f["bytes"]))
    bits = p.read_bytes()
    axes = root/"axes"/(stem+".bin")
    if not axes.exists():
        io.save(axes, prev.get(f["url"], 8388608, 16384, f["bytes"]))
    block = axes.read_bytes()
    image = bits.ljust(8388608, b"\0")+block
    with prev.maze.h5py.File(prev.maze._Header(image, f["bytes"]), "r") as h:
        ra, pr = stem.split("Rayleigh_")[1].split("_Prandtl_")
        d = h["dimensions"]
        if (h.attrs["dataset_name"] != "rayleigh_benard"
                or not np.isclose(h.attrs["Rayleigh"], float(ra))
                or not np.isclose(h.attrs["Prandtl"], float(pr))
                or list(d.attrs["spatial_dims"]) != ["x", "y"]
                or not all(np.all(np.diff(d[k][:]) > 0) for k in ("x", "y", "time"))):
            raise ValueError("changed RB dimensions")
        info = dict(Rayleigh=float(h.attrs["Rayleigh"]), Prandtl=float(h.attrs["Prandtl"]),
                    axis_sha256=io.digest(block), times=d["time"][START:START+11].astype(float).tolist())
        for k, shape, offset in zip(CHANNELS, SHAPES, OFFSETS):
            data = h[k]
            if (data.shape != shape or data.dtype.str != "<f4" or data.chunks
                    or data.compression or data.id.get_offset() != offset):
                raise ValueError("different HDF5 field "+k)
    return io.digest(bits), info


def _piece(root, files, g, j):
    path = root/"tmp"/(g+f".{j}.npz")
    pin = path.with_suffix(".sha256")
    if path.exists() and pin.exists() and io.digest(path.read_bytes()) == pin.read_text():
        return
    if path.exists() and pin.exists():
        raise ValueError("changed RB checkpoint "+str(path))
    stem, i = g.rsplit("-", 1)
    f = files[stem]
    start = OFFSETS[j] + (int(i)*200+START)*FRAME*(j+1)
    size = (9 if j else 11)*FRAME*(j+1)
    raw = prev.get(f["url"], start, size, f["bytes"])
    field = np.frombuffer(raw, dtype="<f4").reshape(-1, *SHAPES[j][2:])
    if not np.isfinite(field).all():
        raise ValueError("bad frame")
    if j:
        x = np.stack([crossfield._exterior(field[..., a]) for a in (0, 1)], axis=1)
        extra = {}
    else:
        x = crossfield._exterior(field[:9])[:, None]
        extra = dict(y=panels.coarsen(field[9:])[:, panels.CORE].astype("f4"))
    bits = io.pack(x=x.astype("f4"), start=start, size=size, sha256=io.digest(raw), **extra)
    io.save(path, bits)
    io.save(pin, io.digest(bits).encode())


def fetch(root, workers, fast=False):
    selection, files = plan()
    _pinned(root/"selection.json", selection, "selection")
    io.json_save(root/"reuse.json", _reuse(selection))
    dest = root/"fast" if fast else root
    if fast:
        groups = {s:selection["group"][s][:n] for s,n in FAST.items()}
        selection = dict(selection, group=groups, reused_ids=64, sample="prefix",
                         development_conditions=sorted(set(io.blocks("RB", sum(
                             [groups[k] for k in ("train", "val", "cal")], [])))))
        _pinned(dest/"selection.json", selection, "fast")
        io.json_save(dest/"reuse.json", _reuse(selection))
    start = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        # Keep the sparse HDF5 metadata buffers bounded during replay.
        with ThreadPoolExecutor(min(workers, 4)) as metadata:
            headers = dict(zip(files, metadata.map(lambda k:_header(root, k, files[k]), files)))
        _pinned(root/"header_hashes.json", {k:v[0] for k,v in headers.items()}, "headers")
        _pinned(root/"clocks.json", {k:v[1] for k,v in headers.items()}, "clocks")
        for split, groups in selection["group"].items():
            if (dest/(split+".json")).exists():
                _verify(dest, split, groups)
                continue
            print("start", split, len(groups), flush=True)
            jobs = [pool.submit(_piece, root, files, g, j) for g in groups for j in (0, 1)]
            for i, job in enumerate(as_completed(jobs), 1):
                job.result()
                if i%8 == 0 or i == len(jobs):
                    print(split, i, "/", len(jobs), round(time.monotonic()-start, 2), flush=True)
            _assemble(root, files, split, groups, dest)
            _verify(dest, split, groups)
            print("ready", dest/split, flush=True)


def _verify(dest, split, groups):
    manifest = json.loads((dest/(split+".json")).read_bytes())
    paths = {split+".npz"}
    if split == "test":
        paths.add("labels/test.npz")
    if (set(manifest["files"]) != paths
            or [r["group"] for r in manifest["records"]] != groups
            or any(io.digest((dest/p).read_bytes()) != manifest["files"][p] for p in paths)):
        raise ValueError("incomplete or modified RB split "+split)


def _assemble(root, files, split, groups, dest):
    xs, ys, records = [], [], []
    for g in groups:
        stem = g.rsplit("-", 1)[0]
        row = dict(group=g, url=files[stem]["url"], bytes=files[stem]["bytes"])
        pieces = []
        for j in (0, 1):
            with np.load(root/"tmp"/(g+f".{j}.npz"), allow_pickle=False) as z:
                pieces.append(z["x"])
                if not j:
                    ys.append(z["y"])
                row[CHANNELS[j]] = dict(start=int(z["start"]), size=int(z["size"]), sha256=str(z["sha256"]))
        xs.append(np.concatenate(pieces, axis=1))
        records.append(row)
    x, y = np.stack(xs), np.stack(ys)
    n = len(groups)
    if (x.shape != (n, 9, 3, 20, 20) or y.shape != (n, 2, 100)
            or x[:, :, :, 5:15, 5:15].any() or not np.isfinite(y).all()
            or not np.isfinite(x).all() or len({io.digest(v.tobytes()) for v in x}) != n):
        raise ValueError("invalid arrays")
    payload = dict(x=x, group=np.asarray(groups), block=np.asarray(io.blocks("RB", groups)))
    hashes = {}
    if split == "test":
        labels = io.pack(y=y, group=np.asarray(groups))
        io.save(dest/"labels"/"test.npz", labels)
        hashes["labels/test.npz"] = io.digest(labels)
    else:
        payload["y"] = y
    bits = io.pack(**payload)
    io.save(dest/(split+".npz"), bits)
    hashes[split+".npz"] = io.digest(bits)
    io.json_save(dest/(split+".json"), dict(files=hashes, records=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    fetch(args.root, args.workers, args.fast)
