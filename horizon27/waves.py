"""Curator for the public scalar wave and maze pressure panels."""
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import h5py
from observatory.h15.rbc import Index
from observatory.h15.ranges import sha, request
from .sampling import saved, deposit, uniform

REV = "f5407e93f3fcfef4dc569dee42996701f9ab55e4"
URL = ("https://huggingface.co/datasets/XifengZhang/FM4PDE-pde-data/"
       "resolve/"+REV+"/wave/wave_test_10000-128-128_id.h5")
SIZE = 7607283392
OID = "8d05ae23cd9ec6313c300d3f879635ec207377d3578aaa14689b0b2aa97e2777"


class Reader(Index):
    def __init__(self, cache):
        self.url = URL
        self.folder = cache
        self.size = SIZE
        self.pos = self.calls = 0


def periodic(root, cache):
    with h5py.File(Reader(cache), "r") as h:
        a = h["full_trajectory"]
        if (a.shape != (10000, 1, 11, 128, 128) or a.chunks != (11, 1, 11, 128, 128)
                or a.dtype.str != "<f4" or a.compression != "lzf" or not a.shuffle
                or h.attrs["fixed_c"] != 1 or h.attrs["base_seed"] != 10000000
                or np.max(np.abs(h["t"][()]-np.arange(11)/10)) > 1e-6):
            raise ValueError("new schema")
        t = np.asarray(h["t"][4:11], dtype=float)
        for i in range(48):
            info = a.id.get_chunk_info_by_coord((11*i, 0, 0, 0, 0))
            if info.filter_mask or info.chunk_offset != (11*i, 0, 0, 0, 0):
                raise ValueError("bad wave index")
            yield root, i, info.byte_offset, info.size, t


def pull(url, start, n, total):
    try:
        return request(url, start, n, total, tries=3)[0]
    except IOError:
        if n <= 524288:
            raise
        m = n//2
        return pull(url, start, m, total)+pull(url, start+m, n-m, total)


def field(task):
    root, i, offset, n, t = task
    key = f"Periodic{i:03}"
    if saved(root, key):
        return key
    b = pull(URL, offset, n, SIZE)
    # Preserve the HDF5 filter pipeline and endian declaration exactly.
    with h5py.File(key, "w", driver="core", backing_store=False) as tmp:
        shape = (11, 1, 11, 128, 128)
        u = tmp.create_dataset("u", shape=shape, chunks=shape, dtype="<f4",
                               shuffle=True, compression="lzf")
        u.id.write_direct_chunk((0, 0, 0, 0, 0), b)
        a = u[()]
    if not np.isfinite(a).all():
        raise ValueError(key)
    q = uniform(128)
    data = q@a[:, 0, 4:11]@q.T
    ids = [f"Periodic-{j:05}" for j in range(11*i, 11*(i+1))]
    deposit(root, key, data, ids, np.tile(t, (11, 1)), offset=offset, nbytes=n, raw=sha(b),
            first=[sha(v.tobytes()) for v in a[:, 0, 0]], url=URL, oid=OID)
    return key


def maze_jobs(root):
    from observatory.h15 import maze as M
    from continuum25.scatter import prior
    old = prior() | {r[0] for r in M.plan()}
    for c in (3, 4):
        prefix = f"Maze-train-chunk_{c}-"
        if c in (1, 2, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19):
            raise ValueError("reserved group")
        if any(s.startswith(prefix) for s in old):
            raise ValueError("reused chunk")
        url = M.M["prefix"]+f"chunk_{c}.hdf5"
        t = np.asarray(M.header(url)[-7:])
        for j in range(100):
            yield root, c, j, url, M.M["size"], t, prefix+f"{j:03}"


def maze_pressure(task):
    root, c, i, url, total, t, ident = task
    key = f"Maze{c}_{i:03}"
    if saved(root, key):
        return key
    unit = 256*256*4
    base = 50331648+unit*i*202
    init = pull(url, base, unit, total)
    b = pull(url, base+unit*46, 7*unit, total)
    a = np.frombuffer(b, "<f4").reshape(7, 256, 256)
    q = uniform(256)
    deposit(root, key, (q@a@q.T)[None], [ident], t[None], raw=sha(b),
            first=[sha(init)], url=url, offset=base+unit*46, nbytes=7*unit)
    return key


def run(args, fn, workers=4):
    errors = []
    with ThreadPoolExecutor(workers) as pool:
        tasks = [pool.submit(fn, item) for item in args]
        print("staged", len(tasks), flush=True)
        for i, item in enumerate(as_completed(tasks), 1):
            try:
                name = item.result()
                if i % 8 == 0 or i == len(tasks):
                    print(name, i, len(tasks), flush=True)
            except Exception as e:
                errors.append(e)
                print(str(e)[:155], flush=True)
    if errors:
        raise errors[0]


if __name__ == "__main__":
    base = Path(sys.argv[1])
    run(periodic(base/"records", base/"fm27"), field)
    run(maze_jobs(base/"records"), maze_pressure)
