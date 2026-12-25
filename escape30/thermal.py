"""Source-specific temperature curators. Keep each entire simulation together."""
import io
import json
import sys
import hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from observatory.h15.ranges import put, request, sha
from inverse29.sampling import uniform, deposit, saved

INDEX = json.loads(Path(__file__).with_name("thermal_index.json").read_bytes())


def raw(base, key, name):
    spec = INDEX[key]
    obj, = (r for r in spec["tree"] if Path(r["path"]).name == name)
    url = "https://raw.githubusercontent.com/"+spec["repo"]+"/"+spec["sha"]+"/"+obj["path"]
    f = base/key/name
    n = obj["size"]
    if f.exists():
        b = f.read_bytes()
    else:
        step = 1 << 21
        b = b"".join(request(url, p, min(step, n-p), n, tries=6)[0] for p in range(0, n, step))
    digest = hashlib.sha1(("blob "+str(n)+"\0").encode()+b).hexdigest()
    if len(b) != n or digest != obj["sha"]:
        raise IOError(url)
    if not f.exists():
        put(f, b)
    return io.BytesIO(b), sha(b)


def layout(points, n):
    d = points.shape[1]
    coords = points*(n-1)
    j = np.rint(coords).astype(int)
    if (len(points) != n**d or not np.isfinite(coords).all()
            or np.max(np.abs(j-coords)) > 2e-5
            or len(np.unique(np.ravel_multi_index(j.T, (n,)*d))) != n**d):
        raise ValueError("irregular grid")
    return tuple(j.T)


def afid(base):
    key = "AFiD"
    f, digest = raw(base, "afid", "RB_Data.mat")
    h = loadmat(f, variable_names=["t", "X_star", "K_star"])
    t = h["t"].ravel()
    if t.shape != (100,) or np.max(np.abs(t-.02*np.arange(100))) > 1e-10:
        raise ValueError("time")
    a = np.empty((97, 97, 100))
    a[layout(h["X_star"][:, ::-1]+.5, 97)] = h["K_star"]
    q = uniform(97)
    series = q@a.transpose(2, 0, 1)@q.T
    windows = [(s, j) for s in (1, 2, 3) for j in range(0, len(t)-6*s, 7*s)]
    ids = [f"AFiD-{s}-{j:02}" for s,j in windows]
    indices = np.array([j+s*np.arange(7) for s,j in windows])
    assert len(windows) == 25
    if not saved(base/"records",key):
        deposit(base/"records", key, series[indices], ids, t[indices], raw=digest,
                windows=indices.tolist(), columns=[1,0], channel="K_star")


def cube(base):
    key = "Cube"
    t, data, hashes = [], [], []
    for i in range(11):
        f, digest = raw(base, "cube", f"Points_1E6_07_{i:05}.npz")
        with np.load(f, allow_pickle=False) as z:
            u = z["data"]
        if (u.shape != (64**3,9) or np.ptp(u[:,0]) != 0
                or abs(u[0,0]-.05*i) > 1.3e-5):
            raise ValueError("frame")
        a = np.empty((64,64,64))
        a[layout(u[:,1:4],64)] = u[:,7]
        t.append(float(u[0,0]))
        data.append(a)
        hashes.append(digest)
    data = np.stack(data)
    q = uniform(64)
    cases, ids, times = [], [], []
    for orient, axis in (("XZ",2), ("XY",3)):
        for start in (0,4):
            for j in range(2,64,4):
                cases.append(q@data[start:start+7].take(j,axis=axis)@q.T)
                ids.append(f"Cube-{orient}-{start}-{j:02}")
                times.append(t[start:start+7])
    assert len(cases) == 64
    if not saved(base/"records",key):
        deposit(base/"records", key, cases, ids, np.array(times), raw=hashes, column=7)


if __name__ == "__main__":
    afid(Path(sys.argv[1]))
    cube(Path(sys.argv[1]))
