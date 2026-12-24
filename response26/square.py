"""Binary curator for the MohitAndSahu square thermal archive.

Download the central directory and selected stored members via HTTP
byte ranges. Never extract archive paths or read other fields as arrays.
Only numeric cell averages, stamps, provenance and checksums survive.
"""
import io
import json
import re
import struct
import sys
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import h5py
import numpy as np

from observatory.h15.ranges import sha, request, put, npfile, read, write
from continuum25.scatter import projection

SOURCE = "https://huggingface.co/datasets/MohitAndSahu/Rayleigh_Benard_convection"
REV = "c957223ce4a0e1661d155939c471ebbedb55ac24"
END = 3750000
SEQUENCE = np.arange(15)[None]+(2000+2200*np.arange(8))[:, None]
CONDITIONS = tuple("RB_"+r+"_"+p for r in ("1.0e8", "1.0e9", "2.0e8", "5.0e7", "5.0e8")
                   for p in ("0.1", "1.0", "10.0", "2.0", "5.0")
                   if p != "0.1" or r in ("1.0e8", "5.0e7"))


def identity(root):
    import requests
    f = root/"index.json"
    if not f.exists():
        r = requests.get(SOURCE.replace("co/datasets/", "co/api/datasets/")+
                         "/tree/"+REV+"/dataset", timeout=45)
        r.raise_for_status()
        write(f, r.json())
    entries = json.loads(f.read_bytes())
    z = {a["path"][8:-4]: a for a in entries
         if a["path"].startswith("dataset/") and a["path"].endswith(".zip")}
    if set(z) != set(CONDITIONS):
        raise ValueError("conditions")
    return z


def directory(root, key, z):
    n = int(z["size"])
    path = z["path"]
    if path != "dataset/"+key+".zip" or n != int(z["lfs"]["size"]):
        raise ValueError("extent")
    url = SOURCE+"/resolve/"+REV+"/"+path
    f = root/"directory"/(key+".zip")
    if not f.exists():
        put(f, request(url, n-END, END, n)[0])
    body = f.read_bytes()
    if len(body) != END:
        raise ValueError("tail")
    tail = sha(body)
    with zipfile.ZipFile(io.BytesIO(body)) as table:
        records = {}
        for item in table.infolist():
            m = re.search(r"/sol_([0-9]+)_([^/]+)\.h5$", item.filename)
            if m is None:
                continue
            i = int(m[1])
            if i in records or item.compress_type != 0 or item.flag_bits & 1:
                raise ValueError("member")
            offset = item.header_offset+n-END
            if not (0 < offset < n-item.file_size and item.file_size == item.compress_size):
                raise ValueError("directory offset")
            records[i] = (item, offset, float(m[2]))
    if sorted(records) != list(range(1, len(records)+1)) or len(records) < SEQUENCE.max():
        raise ValueError("missing timestamps")
    return url, n, tail, records


def unpack(u, payload, stamp):
    if u["temp"].shape != (258, 258) or u["temp"].dtype.str != "<f4":
        raise ValueError("temperature")
    # Require hard, internal datasets in a bounded in-memory file.
    for key, raw in (("temp", 258*258*4), ("time", 4)):
        v = u[key]
        if (v.external or v.is_virtual or v.chunks or v.compression or
                v.id.get_storage_size() != raw or v.id.get_offset() is None or
                v.id.get_offset()+raw > len(payload)):
            raise ValueError("storage")
    t = float(u["time"][()])
    if not np.isfinite(t) or abs(t-stamp) > .000052:
        raise ValueError("rounding of clock")
    v = u["temp"][...]
    if not np.isfinite(v).all() or max(abs(v[0]-1).max(), abs(v[-1]).max()) > 1.e-5:
        raise ValueError("plates")
    p = projection()
    w = (p@v[1:-1, 1:-1].T@p.T).astype("<f4")
    return t, w


def get_frame(root, key, i, source):
    url, n, tail, table = source
    item, offset, stamp = table[i]
    file = root/"pieces"/key/f"{i}.npz"
    if not file.exists():
        raw = request(url, offset, item.file_size+280, n)[0]
        sig, _, flag, method, _, _, crc, packed, original, fn, ex = struct.unpack_from(
            "<I5H3I2H", raw)
        if (sig != 0x04034b50 or flag != item.flag_bits or method != 0 or
                crc != item.CRC or packed != original or original != item.file_size or
                raw[30:30+fn].decode() != item.filename or fn+ex > 250):
            raise ValueError("local header")
        start = 30+fn+ex
        payload = raw[start:start+original]
        if len(payload) != item.file_size or zipfile.crc32(payload) != item.CRC:
            raise ValueError("bad frame CRC")
        with h5py.File(io.BytesIO(payload), "r") as u:
            if not all(isinstance(u.get(k, getlink=True), h5py.HardLink) for k in ("temp","time")):
                raise ValueError("external dataset")
            t, w = unpack(u, payload, stamp)
        npfile(file, member=sha(payload), address=offset, directory=tail,
               crc=crc, stamp=t, grid=w, check=sha(w.tobytes()))
    q = read(file)
    if (str(q["directory"]) != tail or int(q["address"]) != offset or
            int(q["crc"]) != item.CRC or sha(q["grid"].tobytes()) != str(q["check"]) or
            abs(float(q["stamp"])-stamp) > .000052):
        raise ValueError("cache")
    return q

def collect(root, workers):
    identity_map = identity(root)
    errors = []
    with ThreadPoolExecutor(workers) as pool:
        jobs = {}
        for key in CONDITIONS:
            source = directory(root, key, identity_map[key])
            for i in SEQUENCE.ravel():
                jobs[pool.submit(get_frame, root, key, int(i), source)] = (key, i)
        for j, task in enumerate(as_completed(jobs), 1):
            try:
                task.result()
            except Exception as exc:
                errors.append(jobs[task])
                if len(errors) < 6:
                    print("failed", jobs[task], type(exc).__name__, str(exc)[:128], flush=True)
                if len(errors) >= 10 and len(errors) > j*.5:
                    for f in jobs:
                        f.cancel()
                    raise RuntimeError("early curator failure")
            if j % 64 == 0 or j == len(jobs):
                print("completed", j, "errors", len(errors), flush=True)
    if errors:
        raise RuntimeError("incomplete windows "+str(len(errors)))
    return release(root)


def release(root):
    z = identity(root)
    records = []
    folder = root/"sealed"/"Square"
    start, stamps, clock = set(), set(), []
    for k, key in enumerate(CONDITIONS):
        a = directory(root, key, z[key])
        prev = -1.
        for j, seq in enumerate(SEQUENCE):
            v = [get_frame(root, key, int(i), a) for i in seq]
            dates = np.array([float(s["stamp"]) for s in v])
            if not np.all(np.diff(dates)>0) or dates[0] <= prev:
                raise ValueError(("non-monotone", key, j))
            prev = dates[-1]
            gap = np.diff(dates)
            clock.append([gap.min(), gap.max(), gap.std()/gap.mean()])
            raw = np.stack([s["grid"] for s in v])
            if raw.shape != (15, 20, 20) or not np.isfinite(raw).all():
                raise ValueError("projection")
            origin = sha(raw[0].tobytes())
            if origin in start:
                raise ValueError("repeated initial")
            start.add(origin)
            members = [str(s["member"]) for s in v]
            if stamps.intersection(members) or len(set(members)) != 15:
                raise ValueError("reused member")
            stamps.update(members)
            y = np.diff(raw[-5:, 8:12, 5:15], axis=0)
            x = raw[:13].copy()
            x[:, 5:15, 5:15] = 0.
            tag = f"{k*8+j}"
            fp = folder/"cache"/(tag+".npz")
            fy = folder/"reference"/(tag+".npz")
            npfile(fp, x=x)
            npfile(fy, delta=y)
            record = dict(key=key, block=j, start=int(seq[0]), url=a[0],
                          temperature="temp", total=a[1], index=a[2],
                          directory_object=z[key]["lfs"]["oid"],
                          sources=members, address=[int(s["address"]) for s in v],
                          stamps=dates.tolist(), initial=origin, input=sha(fp.read_bytes()),
                          response=sha(fy.read_bytes()))
            write(folder/"proof"/(tag+".json"), record)
            records.append(record)
    file = folder/"records.json"
    write(file, records)
    print("verified", len(stamps), len(records), sha(file.read_bytes()))
    print("clocks", np.min(clock, axis=0), np.max(clock, axis=0))


if __name__ == "__main__":
    collect(Path(sys.argv[1]), int(sys.argv[2]))
