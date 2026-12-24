"""Pinned data-only transfers. Never deserialize external pickles or code."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import sys
import time
import json
import shutil
from observatory.h15.ranges import request, sha, put, write

BASE = "https://huggingface.co/datasets/sogeeking/"
PINS = {
    "Extreme": (BASE+"wave_ood/resolve/6f7241270d6ffbc489769419e9b32f0843f560f2/val.h5",
                117982064, "d35fb378b897061748db560098151e67612633cb0a7b7ea6bc6605b6a5578b25"),
    "DampedVal": (BASE+"wave/resolve/758c061b711fdc49f585ebb8d31082c20719a96b/val.h5",
                  1179774224, "9c31a3d373b08e9acf3d21bea66ad521d9c4a0897d50fa180480f99a3322fc15"),
}
ZEN = "https://zenodo.org/records/15276384/files/Rayleigh-Benard-all-data.zip?download=1"
TOTAL = 9914248906
OFFSETS = (0, 2478619193, 4957052406, 7435706058, TOTAL)
SIZES = (2478619073, 2478433091, 2478653530, 2478542118)
CRC = (4189662737, 3871165225, 133507008, 2319732530)
MEMBER = 2647655266
CHECK = "f51519b9f2ba7f44f020ee2fcaf54040"
BLOCK = 4 << 20


def digest(f):
    h = hashlib.sha256()
    with f.open("rb") as fp:
        for x in iter(lambda: fp.read(BLOCK), b""):
            h.update(x)
    return h.hexdigest()


def get(url, size, start, stop, folder, jobs=3):
    folder.mkdir(parents=True, exist_ok=True)
    tic = time.monotonic()
    offsets = range(start, stop, BLOCK)

    def one(i):
        n = min(BLOCK, stop-i)
        raw = folder/f"{i}.bin"
        receipt = folder/f"{i}.json"
        if not raw.exists():
            if receipt.exists():
                raise ValueError("missing received block")
            data, _ = request(url, i, n, size, tries=5)
            if len(data) != n:
                raise IOError("incomplete")
            put(raw, data)
        else:
            data = raw.read_bytes()
        if len(data) != n:
            raise ValueError("incomplete block")
        pin = sha(data)
        write(receipt, dict(start=i, size=n, total=size, sha=pin, url=url))
        return pin

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        work = {}
        for j, i in enumerate(offsets):
            for at in offsets[j:j+jobs*2]:
                if at not in work:
                    work[at] = pool.submit(one, at)
            pin = work.pop(i).result()
            if j % 8 == 0:
                print(folder.name, j+1, len(offsets), round(time.monotonic()-tic, 1), flush=True)
            yield i, pin


def waves(root, name, jobs=3):
    url, n, check = PINS[name]
    folder = root/name
    out = root/(name+".h5")
    if not out.exists():
        files = list(get(url, n, 0, n, folder, jobs))
        tmp = out.with_suffix(".part")
        with tmp.open("wb") as fp:
            for j, value in files:
                raw = (folder/f"{j}.bin").read_bytes()
                if sha(raw) != value or fp.tell() != j:
                    raise ValueError("block")
                fp.write(raw)
        if tmp.stat().st_size != n or digest(tmp) != check:
            raise ValueError("archive")
        tmp.replace(out)
    if out.stat().st_size != n or digest(out) != check:
        raise ValueError("file")
    # Free only replicated staging blocks. Keep the range ledger.
    for off in range(0, n, BLOCK):
        p = folder/f"{off}.bin"
        if p.is_file() and not p.is_symlink():
            p.unlink()
    print("verified", name, n, flush=True)


def archive(root, part, jobs=3):
    if part not in range(4):
        raise ValueError("part")
    lo, hi = OFFSETS[part:part+2]
    folder = root/f"part{part}"
    if shutil.disk_usage(root).free < hi-lo+(3 << 30) and not folder.exists():
        raise IOError("insufficient reserve")
    offsets = list(get(ZEN, TOTAL, lo, hi, folder, jobs))
    write(folder/"range.json", dict(lo=lo, hi=hi, folder=folder.name, pieces=offsets))
    print("complete part", part, hi-lo, flush=True)


def chunks(root, i):
    f = root/f"part{i}"
    rec = json.loads((f/"range.json").read_bytes())
    lo, hi = OFFSETS[i:i+2]
    if rec["lo"] != lo or rec["hi"] != hi:
        raise ValueError("boundaries")
    for (j, pin), off in zip(rec["pieces"], range(lo, hi, BLOCK), strict=True):
        x = (f/f"{j}.bin").read_bytes()
        if off != j or sha(x) != pin or len(x) != min(BLOCK, hi-off):
            raise ValueError("transfer")
        yield x


def complete(root):
    # MD5 is the publisher's integrity tag. Also pin the independent SHA-256.
    h = hashlib.md5(usedforsecurity=False)
    g = hashlib.sha256()
    for i in range(4):
        for raw in chunks(root, i):
            h.update(raw)
            g.update(raw)
    if h.hexdigest() != CHECK:
        raise ValueError("published archive checksum")
    write(root/"zen.json", dict(total=TOTAL, md5=CHECK, sha256=g.hexdigest(), url=ZEN))
    print("verified Zenodo", g.hexdigest(), flush=True)


if __name__ == "__main__":
    raw = Path(sys.argv[1])
    raw.mkdir(parents=True, exist_ok=True)
    jobs = int(sys.argv[2])
    for key in sys.argv[3:]:
        if key in PINS:
            waves(raw, key, jobs)
        elif key == "verify":
            complete(raw)
        else:
            archive(raw, int(key), jobs)
