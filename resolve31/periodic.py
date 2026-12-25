"""Curator for the public scalar wave panel."""
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import h5py
from observatory.h15.rbc import Index
from observatory.h15.ranges import sha, request
from inverse29.sampling import saved, deposit, uniform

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
        for i in range(192,216):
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


if __name__=="__main__":
    from horizon27.waves import run
    base=Path(sys.argv[1])
    run(periodic(base/"records",base/"fm31"),field,int(sys.argv[2]))
