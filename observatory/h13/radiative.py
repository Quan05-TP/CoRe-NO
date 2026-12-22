"""H13 withheld system from The Well, turbulent_radiative_layer_2D (CC BY 4.0).

python -Bu -m observatory.h13.radiative ../work/h13_data/radiative/fast --workers 3

Use only for evaluation, never to fit readers, select checkpoints, or calibrate.
The 64 trajectories form a custom draw from the 72 public train trajectories.
Each of nine cooling times supplies seven trajectories
and one SHA-ordered condition supplies an eighth. Keep the cooling time as
the resampling block. Independent initial conditions across blocks are not
assumed. Inspect selection.json and test.json only in the curator workspace.
Frames 42–50 are inputs. Frames 51–52 supply hidden pressure. The same
native central half on each axis is zeroed before pooling as in H12.
Channel positions 1 and 2 are direct velocity components along the first
and second spatial axes. Read each component as an individual measurement.
The grid is rectangular. Its 128 x 384 cells cover lengths 1 x 3 before
projection onto 20 x 20 cells. The stored interval is about 1.597033 in
simulation time. Query files contain neither cooling times as features nor
the interior responses. Group and block IDs are for evaluator use only.
The selection and clock pins cover the exact IDs and HDF5 metadata.
The test manifest records per-range SHA-256, offsets and lengths. Only
requested byte ranges are checked. No checksum of an entire HDF5 is implied.
See https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_2D
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import h5py
import numpy as np
from ident import crossfield, panels
from observatory import data as io
from observatory.h11 import data as net

REV = "2ee7756575ff6f90981d0308cbcb6a2ab5995bdc"
DATASET = "https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_2D"
SOURCE = DATASET + "/resolve/" + REV + "/data/train/"
CONDITIONS = ("0.03", "0.06", "0.10", "0.18", "0.32", "0.56", "1.00", "1.78", "3.16")
TOTAL = 654311424
FRAME = 128 * 384 * 4
START = 42
FIELDS = {"pressure": (176160768, 1, 11), "velocity": (335544320, 2, 9)}
SELECTION = "5df5226f04220413f8a8c13492aac4379d588d4eb2aba1cbbbc0bcd3dc681333"
CLOCKS = "d28980ee0f3af92505a508ed0f5499d0dfb62dcc2db327d6b20e59558758fa10"


def plan():
    def order(s):
        return io.digest(("H13-radiative-v1|" + s).encode())

    blocks = sorted(CONDITIONS, key=order)
    items = []
    for j, block in enumerate(blocks):
        name = "turbulent_radiative_layer_tcool_" + block
        order_ids = sorted(range(8), key=lambda i: order(f"{name}-{i:03d}"))
        for i in order_ids[:8 if j == 0 else 7]:
            items.append(dict(group=f"Radiative-train-{name}-{i:03d}", block="tcool_" + block,
                              index=i, url=SOURCE + name + ".hdf5"))
    return dict(dataset=DATASET, revision=REV, partition="train",
                purpose="evaluation only, custom holdout", observed=list(range(START, START+9)),
                target=[START+9, START+10], channels=["pressure", "velocity_x", "velocity_y"],
                axes=["x", "y"], sample=items)


def header(url):
    raw = net.get(url, 0, 65536, TOTAL)
    dims = net.get(url, 8388608, 16384, TOTAL)
    with h5py.File(net.maze._Header(raw.ljust(8388608, b"\0") + dims, TOTAL), "r") as f:
        if list(f["dimensions"].attrs["spatial_dims"]) != ["x", "y"]:
            raise ValueError("axes")
        for field, (offset, n, _) in FIELDS.items():
            a = f[("t0_fields/" if n == 1 else "t1_fields/") + field]
            expected = (8, 101, 128, 384) + (() if n == 1 else (n,))
            if (a.shape != expected or a.dtype.str != "<f4" or a.chunks or a.compression
                    or a.id.get_offset() != offset):
                raise ValueError("unexpected source " + url)
        t = f["dimensions/time"][START:START+11]
        if not np.all(np.diff(t) > 0):
            raise ValueError("nonmonotone timestamps")
        return dict(header=io.digest(raw), dimensions=io.digest(dims), times=t.tolist())


def location(row, field):
    offset, n, frames = FIELDS[field]
    start = offset + (row["index"] * 101 + START) * n * FRAME
    return start, n * frames * FRAME


def piece(folder, row, field):
    path = folder / (row["group"] + "." + field + ".npz")
    pin = path.with_suffix(".sha256")
    if path.exists() and pin.exists() and io.digest(path.read_bytes()) == pin.read_text():
        return
    start, size = location(row, field)
    bits = net.get(row["url"], start, size, TOTAL)
    raw = np.frombuffer(bits, dtype="<f4").reshape(-1, 128, 384, FIELDS[field][1])
    if not np.isfinite(raw).all():
        raise ValueError("invalid data")
    x = np.stack([crossfield._exterior(raw[:9, :, :, j]) for j in range(raw.shape[-1])], axis=1)
    extra = {}
    if field == "pressure":
        extra["y"] = panels.coarsen(raw[9:, :, :, 0])[:, panels.CORE].astype("f4")
    payload = io.pack(x=x.astype("f4"), start=start, size=size, sha256=io.digest(bits), **extra)
    io.save(path, payload)
    io.save(pin, io.digest(payload).encode())


def download(root, workers):
    p = plan()
    if net.json_digest(p) != SELECTION:
        raise ValueError("unexpected trajectory draw")
    io.json_save(root / "selection.json", p)
    folder = root / "pieces"
    files = sorted(set(row["url"] for row in p["sample"]))
    started = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        if not (root / "clocks.json").exists():
            clocks = dict(zip(files, pool.map(header, files)))
            io.json_save(root / "clocks.json", clocks)
        if io.digest((root / "clocks.json").read_bytes()) != CLOCKS:
            raise ValueError("HDF5 metadata changed")
        print("headers checked", len(files), round(time.monotonic()-started, 2), flush=True)
        jobs = [pool.submit(piece, folder, row, field) for row in p["sample"] for field in FIELDS]
        for i, job in enumerate(as_completed(jobs), 1):
            job.result()
            if i % 4 == 0:
                print("ranges", i, "/", len(jobs), round(time.monotonic()-started, 2), flush=True)


def assemble(root):
    folder = root / "pieces"
    selection = json.loads((root / "selection.json").read_bytes())
    if net.json_digest(selection) != SELECTION or io.digest((root / "clocks.json").read_bytes()) != CLOCKS:
        raise ValueError("selection or geometry mismatch")
    seen, records, xs, ys, cleanup = set(), [], [], [], []
    for row in selection["sample"]:
        fields = []
        record = dict(group=row["group"], block=row["block"], url=row["url"], bytes=TOTAL)
        for field in FIELDS:
            path = folder / (row["group"] + "." + field + ".npz")
            pin = path.with_suffix(".sha256")
            if io.digest(path.read_bytes()) != pin.read_text():
                raise ValueError(f"corrupt cache {path.name}")
            with np.load(path, allow_pickle=False) as z:
                start, size = location(row, field)
                if (int(z["start"]), int(z["size"])) != (start, size):
                    raise ValueError("misrouted range")
                key = "t0_fields/pressure" if field == "pressure" else "t1_fields/velocity"
                record[key] = dict(start=start, size=size, sha256=str(z["sha256"]))
                fields.append(z["x"])
                if field == "pressure":
                    ys.append(z["y"])
            cleanup.extend([path, pin])
        x = np.concatenate(fields, axis=1)
        record["query_sha256"] = io.digest(x.tobytes())
        for digest in (record["query_sha256"], record["t0_fields/pressure"]["sha256"],
                       record["t1_fields/velocity"]["sha256"]):
            if len(digest) != 64 or digest in seen:
                raise ValueError("missing or duplicate range or history")
            seen.add(digest)
        xs.append(x)
        records.append(record)
    x, y = np.stack(xs), np.stack(ys)
    if (x.shape != (64, 9, 3, 20, 20) or y.shape != (64, 2, 100)
            or x.dtype.str != "<f4" or y.dtype.str != "<f4"
            or not np.isfinite(x).all() or not np.isfinite(y).all() or x[..., 5:15, 5:15].any()):
        raise ValueError("invalid projection")
    group = np.array([r["group"] for r in records])
    block = np.array([r["block"] for r in records])
    labels = io.pack(y=y, group=group)
    queries = io.pack(x=x, group=group, block=block)
    pins = {"labels/test.npz": io.digest(labels), "test.npz": io.digest(queries)}
    io.save(root / "labels/test.npz", labels)
    io.save(root / "test.npz", queries)
    io.json_save(root / "test.json", dict(files=pins, records=records, selection=SELECTION, clocks=CLOCKS))
    for file in cleanup:
        file.unlink()
    print("ready", pins, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory for radiative/fast files")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--offline", action="store_true", help="assemble from completed private pieces")
    args = parser.parse_args()
    if (args.root / "test.json").exists():
        report = json.loads((args.root / "test.json").read_bytes())
        pins = report["files"]
        if set(pins) != {"test.npz", "labels/test.npz"} or any(
                io.digest((args.root / k).read_bytes()) != v for k, v in pins.items()):
            raise ValueError("invalid archived files")
        if (io.digest((args.root / "selection.json").read_bytes()) != SELECTION
                or io.digest((args.root / "clocks.json").read_bytes()) != CLOCKS):
            raise ValueError("invalid manifest")
        print("verified", pins)
        return
    if not args.offline:
        download(args.root, args.workers)
    assemble(args.root)


if __name__ == "__main__":
    main()
