"""Independent seven-frame locks for each source block."""
import json
import numpy as np
from continuum25 import intake as I
from observatory.h15.ranges import sha, read, write, npfile

GRID = I.sites()
INDICES = np.flatnonzero(GRID[:, 2] >= -4)
SITES = GRID[INDICES]
if (SITES.shape != (333, 3) or np.min(SITES[:, 2]) != -4 or np.max(SITES[:, 2]) != 0
        or ((SITES[:, :2] >= 5) & (SITES[:, :2] < 15)).all(1).any()):
    raise ValueError("measurement support")


def uniform(n):
    bins = np.floor((np.arange(n)+.5)*20/n).astype(int)
    q = np.eye(20)[bins].T
    if not q.sum(1).min() or not np.all(q.sum(0) == 1):
        raise ValueError("empty bin")
    return q/q.sum(axis=1, keepdims=True)


def history(a):
    n = len(a)
    if a.shape != (n, 7, 20, 20) or not np.isfinite(a).all() or a.dtype != np.float32:
        raise ValueError("wrong geometry")
    i, j, t = SITES.T
    x = np.ascontiguousarray(a[:, 4+t, i, j])
    if x.shape != (n, 333):
        raise ValueError("layout")
    return x


def saved(root, key):
    f = root/"index"/(key+".json")
    if not f.exists():
        return False
    r = json.loads(f.read_bytes())
    for stage in ("observed", "sealed"):
        if sha((root/stage/(key+".npz")).read_bytes()) != r[stage]:
            raise ValueError("changed "+key)
    return True


def deposit(root, key, a, ids, times, **provenance):
    a = np.asarray(a, dtype="<f4")
    x = history(a)
    y = np.ascontiguousarray(np.diff(a[:, -5:, 8:12, 5:15], axis=1).reshape(len(a), 160))
    test = (a[:, -1, 8:12, 8:12]-a[:, -2, 8:12, 8:12]).reshape(-1, 16)
    if (not np.array_equal(y[:, I.CORE], test) or len(ids) != len(a) or
            times.shape != (len(a), 7) or not np.all(np.diff(times, axis=1) > 0)):
        raise ValueError("target or time axis")
    record = dict(key=key, ids=ids, n=len(a), facts=provenance, times=times.tolist())
    for stage, item in (("observed", x), ("sealed", y)):
        path = root/stage/(key+".npz")
        npfile(path, data=item)
        record[stage] = sha(path.read_bytes())
    write(root/"index"/(key+".json"), record)
    if not saved(root, key):
        raise IOError(key)
