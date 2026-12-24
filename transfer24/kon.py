"""Stream the four double-precision arrays one trajectory at a time.

Chunk, deflate, archive, typed headers and missing-cell masks have separate
checks. Neither file names from outside nor pickle determine a path.
"""
from pathlib import Path
import io
import struct
import zlib
import sys
import numpy as np
from observatory.h15.ranges import sha, write
from observatory.h22.outgroup import weights
from . import download as D, archive as A

PART = 200
NT = 100
N = 128
CUTS = (17, 42, 67, 92)
HEADER = 26214976
BYTES = NT * N * N * 8
NAME = "Dedalus"


def basename(i):
    return f"Benard_data_nx_128_nz_128_nt_100_{i*PART}-{(i+1)*PART}.npz"


def inflate(raw, i):
    # Only the local file, deflate payload and data descriptor are
    # consumed. The tar-like path extraction API is never invoked.
    n = D.SIZES[i]
    h = zlib.decompressobj(-15)
    value = 0
    total = 0
    suffix = b""
    for j, x in enumerate(D.chunks(raw, i)):
        if not j:
            a,b = struct.unpack_from("<HH", x, 26)
            if (x[:4] != b"PK\x03\x04" or struct.unpack_from("<HH", x, 6) != (8,8)
                    or x[30:30+a] != basename(i).encode() or a+b > 1024):
                raise ValueError("outer header")
            x = x[30+a+b:]
        end = min(n, len(x))
        data = h.decompress(x[:end], D.BLOCK*4)
        if h.unconsumed_tail or h.unused_data:
            raise ValueError("unexpected extent")
        suffix += x[end:]
        n -= end
        total += len(data)
        value = zlib.crc32(data, value)
        if total > D.MEMBER:
            raise ValueError("expanded size")
        yield data
    if not h.eof or n or total != D.MEMBER or value != D.CRC[i]:
        raise ValueError("payload integrity")
    if suffix[:4] != b"PK\x07\x08" or struct.unpack_from("<III", suffix, 4) != (
            D.CRC[i], D.SIZES[i], D.MEMBER):
        raise ValueError("descriptor")


def check_header(buf):
    if len(buf) != HEADER:
        raise ValueError("prefix")
    checks = {"n_samples": ((), "<i8"), "inputs": ((PART,N,N), "<f8"),
              "outputs": ((PART,NT,N,N), "<f8")}
    pos = 0
    signatures = []
    for field, (shape, dtype) in checks.items():
        a, b = struct.unpack_from("<HH", buf, pos+26)
        if (buf[pos:pos+4] != b"PK\x03\x04" or struct.unpack_from("<HH", buf, pos+6) != (0,0)
                or buf[pos+30:pos+30+a] != (field+".npy").encode()):
            raise ValueError("invalid stored array")
        pos += 30+a+b
        g = io.BytesIO(buf[pos:pos+128])
        if np.lib.format.read_magic(g) != (1,0):
            raise ValueError("version")
        spec = np.lib.format.read_array_header_1_0(g)
        if spec != (shape,False,np.dtype(dtype)) or g.tell() != 128:
            raise ValueError(("array header", spec))
        pos += 128
        if field == "n_samples":
            if struct.unpack_from("<q", buf, pos)[0] not in (PART, PART*4):
                raise ValueError("sample count")
            pos += 8
        elif field == "inputs":
            for _ in range(PART):
                end = pos + 8*N*N
                if not np.isfinite(np.frombuffer(buf[pos:end], dtype="<f8")).all():
                    raise ValueError("initial")
                signatures.append(sha(buf[pos:end]))
                pos = end
    if pos != HEADER or len(signatures) != PART:
        raise ValueError("alignment")
    return signatures


class Stream:
    def __init__(self, source):
        self.source = iter(source)
        self.tail = b""

    def take(self, n):
        data = [self.tail]
        total = len(self.tail)
        while total < n:
            a = next(self.source, b"")
            if not a:
                raise ValueError("truncated")
            data.append(a)
            total += len(a)
        joined = b"".join(data)
        self.tail = joined[n:]
        return joined[:n]

    def check_end(self):
        suffix = self.tail + b"".join(self.source)
        if len(suffix) != D.MEMBER-HEADER-PART*BYTES or suffix[:4] != b"PK\x01\x02":
            raise ValueError("inner ZIP directory")
        if suffix[-22:-18] != b"PK\x05\x06":
            raise ValueError("inner ZIP end")


def quadrature():
    x = np.arange(N)/N
    z = .5-.5*np.cos(np.pi*(np.arange(N)+.5)/N)
    return weights(x), weights(z)


def project(series):
    if series.shape != (NT,N,N) or not np.isfinite(series).all():
        raise ValueError("finite trajectory")
    # The authors' generator uses ChebyshevT in z. Test the wall
    # orientation using only exterior points after the initial lift.
    hot, cold = series[4:, :, 0].mean(), series[4:, :, -1].mean()
    if abs(hot-1) > .05 or abs(cold) > .05:
        raise ValueError("orientation")
    idx = np.array(CUTS)[:,None] + np.arange(-12,3)
    if idx.min() < 0 or idx.max() >= NT or np.unique(idx).size != idx.size:
        raise ValueError("intervals")
    wx, wz = quadrature()
    field = (wx @ series[idx] @ wz.T).astype("<f4")
    return A.masked(field)


def part(home, i):
    if i not in range(4):
        raise ValueError(i)
    g = Stream(inflate(home/"raw", i))
    signatures = check_header(g.take(HEADER))
    initial = []
    for j, key in enumerate(signatures):
        data = g.take(BYTES)
        v = np.frombuffer(data, dtype="<f8").reshape(NT,N,N)
        init = sha(v[0].tobytes())
        initial.append(init)
        x, y = project(v)
        A.save(home/"sealed", NAME, i*PART+j, x, y, input_hash=key, initial=init,
               native=sha(data), part=i, row=j, cuts=CUTS)
        if not j % 50:
            print(i, j, flush=True)
    g.check_end()
    entry = dict(part=i, start=PART*i, size=PART, archive=D.ZEN, crc=D.CRC[i],
                 inputs=len(set(signatures)), initial=len(set(initial)))
    write(home/"sealed"/NAME/f"part{i}.json", entry)
    print(entry, flush=True)


def roster(home):
    seen = set()
    states = set()
    root = home/"sealed"/NAME
    duplicates = []
    for i in range(4):
        record = A.doc(root/f"part{i}.json")
        if record["crc"] != D.CRC[i] or record["size"] != PART:
            raise ValueError("part")
        for j in range(PART):
            index = j+PART*i
            tag = A.doc(root/"proof"/f"{index}.json")
            if tag["initial"] in states or tag["input_hash"] in seen:
                duplicates.append(index)
            seen.add(tag["input_hash"])
            states.add(tag["initial"])
    return dict(total=4*PART, inputs=len(seen), initial=len(states), withheld=duplicates,
                clusters=4*PART-len(duplicates), cuts=list(CUTS))


if __name__ == "__main__":
    home = Path(sys.argv[1])
    for stage in sys.argv[2:]:
        if stage == "verify":
            D.complete(home/"raw")
            result = roster(home)
            print(result)
            write(home/"sealed"/NAME/"source.json", result)
        else:
            part(home, int(stage))
