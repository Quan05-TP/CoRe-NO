"""Build H14 Rayleigh–Bénard convection inputs from The Well, CC BY 4.0.

Run from the checkout root with the optional H13 curator cache.
python -Bu -m observatory.h14.convection ../work/h14_data/convection --cache ../work/h13_data/convection --work ../work

Reserve tmp, initial and labels for the curator. Use frame-index order 60,68,76,84,
92..100 with buoyancy and two velocity components on native array axes.
Only buoyancy exists on the four earlier frames. Velocity slots there are
zero padding, never selectable. Keep all test truth sealed until scoring.

Public source https://huggingface.co/datasets/polymathic-ai/rayleigh_benard
Initial condition definition https://github.com/RudyMorel/the-well-rbc-sf/blob/8a45cb3803dd2d50dc2c80a08b796976d0ccbba5/src/generate_rbc.py
H13 reserved entire earlier files, including trajectories never used. Here
we reconstruct the historical trajectory lists within those files instead.
The remaining 38 train and 12 valid trajectories are disjoint by ID and
cover six conditions held out of current development. Historical projects
used those conditions. Initial perturbation families recur across different
physical parameters. Do not treat these draws as independent noise seeds.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import requests

from ident import crossfield, panels
from observatory import data as io
from observatory.h11 import data as h11
from observatory.h12 import data as h12
from observatory.h13 import convection as h13

EARLY = (60, 68, 76, 84)
HISTORY = EARLY + tuple(range(92, 101))
TARGET = (101, 102)
COUNTS = dict(train=32, val=16, cal=16, test=50)
SELECTION = "e9d22809de91a79ef8dd5496ed0d880c9fa691f2315828927965ab749911a1fb"
HEADERS = "f077e609c9c3c26eb8a193318a002f722ee63053c6a984f50c146ef744ca8f29"
INITIAL = "112dd42d0c2da1300138fd59485376a4373acfee60e14d464f7aa773b04068d0"
OLD_FRAMES = "a344b4ace3aba5fd5ded44fea94bccff3eda7d9c2b3897c1dcb9ca1477490b20"
SPLITS = {
    "train": "1ca7198d30f4e1aadcba9dca6a00f51c62c3ad2eabf4f1a269ab8cd0bfc02b2f",
    "val": "8d4c5e111620d321585ac2756abc850b6fb3dedae1744a538c7a008780be95d4",
    "cal": "07209552ec65eb3192659d783fc88d694e9e9483c1a9f5695b8cb6cdb111cd5e",
    "test": "4da7b5b174909272f4e8c68f3befcba65c8fc7ddf6f9e157f71f20c9eb55f27b",
}
EXCLUSIONS = "5e0ff098d3e26507117d663142d266e2f891d771ad210aefd9641b081b637a25"
EXTRA = {
    "well-rb-projected-holdout/manifest.json": "0736cd14fcb3e7236be2633b7fc175d768bf60fdf9feb5cc078b1381a7d9f530",
    "well-rb-sealed/manifest.json": "9f973b31c9238bde64f55ba94735b078e3b5ff7e4d8bd744336d024a83d08591",
}
# Union of early projects. Pilot used the first four train members of
# 1e6/1. The older all2 archive includes three entire train files.
EARLY_TRAIN = {"1e6_Prandtl_1": 4, "1e6_Prandtl_5e-1": 40,
               "1e6_Prandtl_2": 40, "1e7_Prandtl_1": 40}


def _early_used(files):
    old = set()
    for stem, item in files.items():
        block = stem.split("Rayleigh_")[-1]
        if stem.startswith("RB-test-") and block in (*EARLY_TRAIN, *h12.RB_CASES):
            n = 5
        elif stem.startswith("RB-valid-") and block in EARLY_TRAIN:
            n = 5
        elif stem.startswith("RB-train-") and block in EARLY_TRAIN:
            n = EARLY_TRAIN[block]
        else:
            continue
        if n > item["shape"][0]:
            raise ValueError(stem)
        old.update(f"{stem}-{i:03d}" for i in range(n))
    return old


def _audit_earlier(work):
    seen = set()
    for path, pin in {**h12.EARLIER, **EXTRA}.items():
        raw = (work / path).read_bytes()
        if io.digest(raw) != pin:
            raise ValueError("changed earlier manifest " + path)
        doc = json.loads(raw)
        entries = doc if isinstance(doc, list) else doc.get(
            "files", doc.get("groups", doc.get("splits", [doc])))
        for row in entries:
            url = row.get("source", row.get("url"))
            part, stem = url.rsplit("/data/", 1)[1].split("/")
            name = f"RB-{part}-{Path(stem).stem}"
            if "trajectories" in row:
                ids = range(row["trajectories"])
            elif "records" in row:
                ids = [r["trajectory"] for r in row["records"]]
            else:
                ids = row.get("trajectory_ids", row.get("episodes"))
            seen.update(f"{name}-{i:03d}" for i in ids)
    return seen


def plan(work=None):
    prior, _, _ = h12.plan(work, work.parent / "outputs/ident/external" if work else None)
    old, _, meta = h11.expand("RB", h11.published()["RB"], h11.index())
    files = meta["files"]
    old.update(h11.plan()[0]["RB"]["group"])
    old.update(prior["RB"]["group"])
    last, _ = h13.plan()
    if h11.json_digest(last) != h13.PINS["selection"]:
        raise ValueError("changed H13 plan")
    old.update(set().union(*last["group"].values()))
    early = _early_used(files)
    if work and early != _audit_earlier(work):
        raise ValueError("early trajectory inventory")
    old.update(early)
    universe = {f"{k}-{i:03d}" for k, f in files.items() for i in range(f["shape"][0])}
    digest = io.digest(("\n".join(sorted(old))+"\n").encode())
    if len(universe) != 1750 or len(old) != 1700 or digest != EXCLUSIONS or old - universe:
        raise ValueError("changed trajectory inventory")
    parts = {s: last["group"][s][:n] for s, n in COUNTS.items() if s != "test"}
    parts["test"] = sorted(universe-old, key=lambda g: io.digest(("h14-rb|" + g).encode()))
    dev = set(io.blocks("RB", parts["train"] + parts["val"] + parts["cal"]))
    test = set(io.blocks("RB", parts["test"]))
    if (test & dev or len(test) != 6 or len(dev) != 26
            or len(set().union(*parts.values())) != sum(COUNTS.values())
            or sum(g.startswith("RB-valid-") for g in parts["test"]) != 12
            or sum(g.startswith("RB-train-") for g in parts["test"]) != 38):
        raise ValueError("invalid split")
    selected = {g.rsplit("-", 1)[0] for groups in parts.values() for g in groups}
    doc = dict(group=parts, frames=list(HISTORY), targets=list(TARGET), revision=h13.REVISION,
               previous_ids=len(old), prior_exclusions_sha256=digest, h13=h13.PINS["selection"],
               early_ledgers={**h12.EARLIER, **EXTRA}, development_conditions=sorted(dev),
               test_conditions=sorted(test), velocity_frames=list(HISTORY[4:]))
    if h11.json_digest(doc) != SELECTION:
        raise ValueError("changed selection")
    return doc, {s:files[s] for s in sorted(selected)}


def _range(f, index, j):
    n = f["shape"][0]
    if not 0 <= index < n or not 0 <= j < 6:
        raise ValueError("invalid member or segment")
    if j == 1:
        # Velocity starts after the buoyancy field and a second scalar field.
        offset = {40:4211081216, 5:553648128}[n]
        unit = 2*h13.FRAME
        first, count = 92, 9
    else:
        offset = h13.OFFSETS[0]
        unit = h13.FRAME
        first, count = (92, 11) if j == 0 else (EARLY[j-2], 1)
    return offset+(200*index+first)*unit, count*unit


def _read_window(f, start, size):
    """Retry a partial transfer from its verified contiguous prefix."""
    offset = start
    end = start+size-1
    raw = bytearray()
    for attempt in range(8):
        url = f["url"]
        if attempt % 2:
            url = url.replace("huggingface.co/", "hf-mirror.com/")
        headers = {"Range":f"bytes={offset}-{end}", "Accept-Encoding":"identity"}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(12, 40)) as r:
                if (r.status_code != 206 or r.headers.get("Content-Range") !=
                        f"bytes {offset}-{end}/{f['bytes']}" or
                        r.headers.get("Content-Encoding", "identity") != "identity"):
                    raise ValueError("different HDF5 range")
                for chunk in r.iter_content(65536):
                    raw.extend(chunk)
                    offset += len(chunk)
                    if len(raw) > size:
                        raise OverflowError("invalid HDF5 response length")
        except (ValueError, requests.RequestException):
            pass
        if len(raw) == size:
            return bytes(raw)
        if attempt != 7:
            time.sleep(min(8, 2**attempt))
    raise RuntimeError(f"incomplete range at {offset}/{end}")


def _piece(root, files, g, j):
    path = root/"tmp"/(g+f".{j}.npz")
    pin = path.with_suffix(".sha256")
    if path.exists() and pin.exists():
        if io.digest(path.read_bytes()) != pin.read_text():
            raise ValueError("changed RB checkpoint " + str(path))
        return
    stem, i = g.rsplit("-", 1)
    f = files[stem]
    start, size = _range(f, int(i), j)
    raw = _read_window(f, start, size)
    field = np.frombuffer(raw, dtype="<f4").reshape(-1, *h13.SHAPES[int(j == 1)][2:])
    if not np.isfinite(field).all():
        raise ValueError("invalid field")
    extra = {}
    if j == 1:
        x = np.stack([crossfield._exterior(field[..., a]) for a in (0, 1)], axis=1)
    else:
        x = crossfield._exterior(field[:9])[:, None]
        if j == 0:
            extra = dict(y=panels.coarsen(field[9:])[:, panels.CORE].astype("f4"))
    bits = io.pack(x=x.astype("f4"), start=start, size=size, sha256=io.digest(raw), **extra)
    io.save(path, bits)
    io.save(pin, io.digest(bits).encode())


def _initial(root, files, g):
    # Only used in a separate dependence audit. No IC enters an input file.
    path = root/"initial"/(g+".npz")
    stem, i = g.rsplit("-", 1)
    f = files[stem]
    start = h13.OFFSETS[0]+int(i)*200*h13.FRAME
    if not path.exists():
        raw = h11.get(f["url"], start, h13.FRAME, f["bytes"])
        q = np.frombuffer(raw, dtype="<f4").reshape(512, 128).astype(float)
        q -= q.mean(0)
        v = q[::8, 16:112:2].ravel()
        if not np.isfinite(v).all() or not np.linalg.norm(v) > 0:
            raise ValueError("initial field")
        io.save(path, io.pack(vector=v/np.linalg.norm(v), sha256=io.digest(raw)))
    with np.load(path, allow_pickle=False) as z:
        return z["vector"], dict(group=g, sha256=str(z["sha256"]), start=start)


def noise_audit(root, files, parts, workers):
    """Check reuse of the initial buoyancy perturbation across parameters."""
    ids = sum([parts[k] for k in ("train", "val", "cal", "test")], [])
    n = len(ids)-len(parts["test"])
    with ThreadPoolExecutor(workers) as pool:
        vectors, records = zip(*pool.map(lambda g:_initial(root, files, g), ids))
    matrix = np.stack(vectors)
    gram = matrix @ matrix.T
    mask = gram >= .999
    if not np.array_equal(mask, mask.astype(int) @ mask > 0):
        raise ValueError("noise clusters not transitive")
    unique = set()
    for row, members in zip(records, mask):
        row["family"] = ids[np.flatnonzero(members)[0]]
        unique.add(row["family"])
    out = dict(
        method="Buoyancy at frame 0, subtract per-column mean, sample [::8,16:112:2], "
               "unit L2, group at cosine >= 0.999. Never used in prediction.",
        total_families=len(unique),
        test_families=len(set(row["family"] for row in records[n:])),
        test_matching_development=int(mask[n:, :n].any(1).sum()),
        minimum_within=float(gram[mask].min()),
        maximum_between=float(gram[~mask].max()),
        records=records)
    if h11.json_digest(records) != INITIAL:
        raise ValueError("unexpected initial conditions")
    report = root/"initial.json"
    if report.exists():
        if h11.json_digest(json.loads(report.read_bytes())["records"]) != INITIAL:
            raise ValueError("changed earlier noise report")
    else:
        io.json_save(report, out)
    print("initial", out["total_families"], out["test_families"], out["test_matching_development"])


def _metadata(root, stem, f, cache):
    def read(name, start, size):
        path = root/name/(stem+".bin")
        if not path.exists():
            prior = cache/name/path.name if cache else None
            raw = prior.read_bytes() if prior and prior.exists() else h11.get(
                f["url"], start, size, f["bytes"])
            io.save(path, raw)
        return path.read_bytes()
    bits, axes = read("headers", 0, 65536), read("axes", 8388608, 16384)
    image = bits.ljust(8388608, b"\0")+axes
    with h11.maze.h5py.File(h11.maze._Header(image, f["bytes"]), "r") as h:
        ra, pr = stem.split("Rayleigh_")[1].split("_Prandtl_")
        d = h["dimensions"]
        if (h.attrs["dataset_name"] != "rayleigh_benard"
                or not np.isclose(h.attrs["Rayleigh"], float(ra))
                or not np.isclose(h.attrs["Prandtl"], float(pr))
                or list(d.attrs["spatial_dims"]) != ["x", "y"]
                or not all(np.all(np.diff(d[k][:]) > 0) for k in ("x", "y", "time"))):
            raise ValueError("changed RB dimensions")
        for j, key in enumerate(h13.CHANNELS):
            data = h[key]
            expected = _range(f, 0, j)[0]-92*h13.FRAME*(j+1)
            shape = tuple(f["shape"]) + ((2,) if j else ())
            if (data.shape != shape or data.dtype.str != "<f4" or data.chunks
                    or data.compression or data.id.get_offset() != expected):
                raise ValueError("different HDF5 field " + key)
        return dict(header_sha256=io.digest(bits), axis_sha256=io.digest(axes),
                    times=d["time"][:][list(HISTORY+TARGET)].astype(float).tolist())


def _reuse(root, cache, parts):
    if cache is None:
        return
    for s in ("train", "val", "cal"):
        h13._verify(cache/"fast", s, parts[s])
        manifest = json.loads((cache/"fast"/(s+".json")).read_bytes())
        for g, row in zip(parts[s], manifest["records"]):
            for j in range(2):
                path = cache/"tmp"/(g+f".{j}.npz")
                if not path.is_file():
                    continue
                bits = path.read_bytes()
                if io.digest(bits) != path.with_suffix(".sha256").read_text():
                    raise ValueError("corrupt development cache")
                with np.load(path, allow_pickle=False) as z:
                    if str(z["sha256"]) != row[h13.CHANNELS[j]]["sha256"]:
                        raise ValueError("development cache and manifest differ")
                io.save(root/"tmp"/path.name, bits)
                io.save(root/"tmp"/path.with_suffix(".sha256").name, io.digest(bits).encode())


def _assemble(root, files, split, ids):
    x = np.zeros((len(ids), len(HISTORY), 3, 20, 20), dtype="f4")
    ys, records = [], []
    for i, g in enumerate(ids):
        stem, number = g.rsplit("-", 1)
        f = files[stem]
        row = dict(group=g, url=f["url"], bytes=f["bytes"], early=[])
        for j in range(6):
            path = root/"tmp"/(g+f".{j}.npz")
            if io.digest(path.read_bytes()) != path.with_suffix(".sha256").read_text():
                raise ValueError("invalid checkpoint")
            with np.load(path, allow_pickle=False) as z:
                start, size = _range(f, int(number), j)
                if start != z["start"] or size != z["size"]:
                    raise ValueError("misrouted bytes")
                item = dict(start=start, size=size, sha256=str(z["sha256"]))
                if j == 0:
                    x[i, 4:, :1] = z["x"]
                    ys.append(z["y"])
                    row[h13.CHANNELS[j]] = item
                elif j == 1:
                    x[i, 4:, 1:] = z["x"]
                    row[h13.CHANNELS[j]] = item
                else:
                    x[i, j-2, 0] = z["x"][0, 0]
                    row["early"].append(dict(frame=EARLY[j-2], **item))
        records.append(row)
    y = np.stack(ys)
    if (y.shape != (len(ids), 2, 100) or x[:, :, :, 5:15, 5:15].any()
            or x[:, :4, 1:].any() or not np.isfinite(x).all() or not np.isfinite(y).all()
            or len({io.digest(item.tobytes()) for item in x}) != len(ids)):
        raise ValueError("invalid projected data " + split)
    out = dict(x=x, group=np.asarray(ids), block=np.asarray(io.blocks("RB", ids)))
    hashes = {}
    if split == "test":
        labels = io.pack(y=y, group=np.asarray(ids))
        io.save(root/"labels"/"test.npz", labels)
        hashes["labels/test.npz"] = io.digest(labels)
    else:
        out["y"] = y
    bits = io.pack(**out)
    io.save(root/(split+".npz"), bits)
    hashes[split+".npz"] = io.digest(bits)
    io.json_save(root/(split+".json"), dict(files=hashes, records=records))


def historical_exterior(work):
    """Find exact duplicate projected frames among retained earlier inputs."""
    paths = [work/d/("RB."+k+".npz") for d in io.ARCHIVES for k in ("train", "val", "test")]
    paths.extend(work/"h10_data"/"source"/("RB."+k+".npz") for k in ("train", "val"))
    paths.extend(work/("h"+str(i)+"_data")/"queries"/"RB.test.npz" for i in (10,11,12))
    paths.extend(work/"h13_data"/"convection"/"fast"/(k+".npz") for k in COUNTS)
    old = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            x = z["x"]
            recent = x[:, -1, 0] if x.ndim == 5 else x[:, -1]
            for g, field in zip(z["group"], recent):
                pin = io.digest(field.astype("<f4").tobytes())
                if old.setdefault(str(g), pin) != pin:
                    raise ValueError("different frame 100 historical projections for " + g)
    return old


def _audit_queries(root, work):
    old = historical_exterior(work)
    if h11.json_digest(old) != OLD_FRAMES:
        raise ValueError("changed historical inputs")
    with np.load(root/"test.npz", allow_pickle=False) as z:
        query = {str(g):io.digest(x[-1,0].astype("<f4").tobytes())
                 for g,x in zip(z["group"],z["x"])}
    if (old.keys() & query.keys() or set(old.values()) & set(query.values())
            or len(set(query.values())) != COUNTS["test"]):
        raise ValueError("duplicate projected exterior")
    io.json_save(root/"audit.json", dict(checked_frame=100, historical_queries=len(old),
                 historical_sha256=OLD_FRAMES, new_queries=query, selection=SELECTION))


def fetch(root, workers, cache=None, work=None, initial=False):
    doc, files = plan(work)
    parts = doc["group"]
    io.json_save(root/"selection.json", doc)
    _reuse(root, cache, parts)
    with ThreadPoolExecutor(min(4, workers)) as pool:
        data = dict(zip(files, pool.map(lambda s:_metadata(root, s, files[s], cache), files)))
    if h11.json_digest(data) != HEADERS:
        raise ValueError("different HDF5 header or clock")
    io.json_save(root/"clocks.json", data)
    start = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        for s, ids in parts.items():
            if not (root/(s+".json")).exists():
                jobs = [pool.submit(_piece, root, files, g, j) for g in ids for j in range(6)]
                for i, future in enumerate(as_completed(jobs), 1):
                    future.result()
                    if i%16 == 0 or i == len(jobs):
                        print(s, i, "/", len(jobs), round(time.monotonic()-start, 2), flush=True)
                _assemble(root, files, s, ids)
            h13._verify(root, s, ids)
            if io.digest((root/(s+".json")).read_bytes()) != SPLITS[s]:
                raise ValueError("changed ranges or exported split " + s)
            print("ready", s, flush=True)
    if work:
        _audit_queries(root, work)
    if initial:
        noise_audit(root, files, parts, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--cache", type=Path, help="H13 convection curator cache")
    parser.add_argument("--work", type=Path, help="audit original historical manifests")
    parser.add_argument("--initial", action="store_true", help="audit frame 0 only on curator")
    args = parser.parse_args()
    fetch(args.root, args.workers, args.cache, args.work, args.initial)
