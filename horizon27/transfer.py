"""Checked, restartable range transfers for the curator. No extraction."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import sys
from observatory.h15.ranges import request, put, sha, write

ARCHIVES = {
    "crawford.h5": ("https://zenodo.org/api/records/17786223/files/"
                    "thermal_20251130_033346.h5/content",
                    274979098, "b54c5f70ff7ed0c0504ddd4be49511ee"),
    "uhh27.zip": ("https://www.fdr.uni-hamburg.de/record/18557/files/data.zip?download=1",
                  177515098, "4e531504344a9e35f6f560965c4bcbd8"),
}
NC = ("https://zenodo.org/api/records/10090744/files/"
      "resolution_tests_256x64.zip/content", 1858993585)


def get(folder, url, size, start, n, step=4194304, workers=3):
    def piece(i):
        offset = start+i
        length = min(step, n-i)
        key = sha(url.encode())[:10]
        part = folder/f"{key}_{offset}_{length}.raw"
        if not part.exists():
            body = request(url, offset, length, size)[0]
            put(part, body)
            write(part.with_suffix(".json"), dict(sha=sha(body), n=length, start=offset))
        else:
            import json
            body = part.read_bytes()
            check = json.loads(part.with_suffix(".json").read_bytes())
            if len(body) != length or check != dict(sha=sha(body), n=length, start=offset):
                raise ValueError("bad cache "+str(part))
        return body
    with ThreadPoolExecutor(workers) as pool:
        return b"".join(pool.map(piece, range(0, n, step)))


def spectral(root):
    import io
    import zipfile
    import struct
    import zlib
    url, size = NC
    length = 300000
    tail = get(root/"parts", url, size, size-length, length)
    z = zipfile.ZipFile(io.BytesIO(tail))
    f = z.getinfo("resolution_tests_256x64/256x64/256x64_s3.nc")
    offset = f.header_offset+size-length
    if (offset, f.compress_type, f.file_size, f.compress_size, f.CRC) != (
            179, 8, 53106646, 50845081, 3100781689):
        raise ValueError("resolution archive changed")
    d = get(root/"parts", url, size, offset, f.compress_size+4096)
    if d[:4] != b"PK\x03\x04":
        raise ValueError("zip signature")
    x, y = struct.unpack_from("<HH", d, 26)
    if d[30:30+x].decode() != f.filename:
        raise ValueError("wrong member")
    block = d[30+x+y:30+x+y+f.compress_size]
    a = zlib.decompress(block, -15)
    if len(a) != f.file_size or zlib.crc32(a) != f.CRC:
        raise ValueError("incorrect decompression")
    path = root/"spectral.nc"
    put(path, a)
    write(root/"spectral.json", dict(url=url, name=f.filename, compressed=sha(block),
                                    sha=sha(a), tail=sha(tail), size=f.file_size))
    return path


def archive(root, name):
    url, size, md5 = ARCHIVES[name]
    f = root/name
    if not f.exists():
        put(f, get(root/"parts", url, size, 0, size))
    h = hashlib.md5()
    q = hashlib.sha256()
    with f.open("rb") as handle:
        for body in iter(lambda: handle.read(4194304), b""):
            h.update(body)
            q.update(body)
    if f.stat().st_size != size or h.hexdigest() != md5:
        raise ValueError("data publisher checksum")
    write(root/(name+".json"), dict(url=url, size=size, md5=md5, sha=q.hexdigest()))
    return f


if __name__ == "__main__":
    base = Path(sys.argv[1])
    for name in sys.argv[2:] or ["spectral", "uhh27.zip", "crawford.h5"]:
        print(name, flush=True)
        print(spectral(base) if name == "spectral" else archive(base, name), flush=True)
