"""Curator of two numerical archives and one laboratory observation."""
from pathlib import Path
import sys
import re
import json
import zipfile
import numpy as np
import h5py
from .sampling import deposit, uniform, sha
from .transfer import archive, spectral


def foam(data, kind):
    head = re.search(rb"\n([0-9]+)\s*\(\s*", data[:1800])
    n = int(head[1])
    if b"ascii;" not in data[:head.start()]:
        raise ValueError(kind)
    body = data[head.end():data.index(b"\n)", head.end())]
    if kind == "points":
        x = np.fromstring(body.translate(None, b"()"), sep=" ").reshape(n, 3)
    elif kind == "faces":
        f = np.fromstring(body.replace(b"(", b" ").replace(b")", b" "),
                          dtype=np.int32, sep=" ").reshape(n, 5)
        if not np.all(f[:, 0] == 4):
            raise ValueError("not quads")
        x = f[:, 1:].copy()
    elif kind == "T":
        for wall, value in [(b"hot", b"278.15"), (b"cold", b"268.15")]:
            if not re.search(rb"\b"+wall+rb"\s*\{[^}]*\buniform\s+"+
                             re.escape(value)+rb"\s*;", data):
                raise ValueError("different thermal walls")
        x = np.fromstring(body, sep=" ").reshape(n)
    else:
        x = np.fromstring(body, dtype=np.int32, sep=" ").reshape(n)
    return x


def geometry(z, folder):
    # For a Cartesian extrusion every owned face is planar. Bounding the
    # six incidences gives exact face locations even after cell renumbering.
    def field(k):
        return foam(z.read(folder+"constant/polyMesh/"+k), k)
    pts, f = field("points"), field("faces")
    owner, neighbour = field("owner"), field("neighbour")
    n = max(owner.max(), neighbour.max())+1
    if (len(f) != len(owner) or f.min() < 0 or f.max() >= len(pts) or
            not np.all(np.bincount(owner)+np.bincount(neighbour, minlength=n) == 6)):
        raise ValueError("mesh topology")
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    for k in range(0, len(f), 65536):
        points = pts[f[k:k+65536]]
        low, high = points.min(1), points.max(1)
        if not np.all((low == high).sum(1) == 1):
            raise ValueError("non Cartesian face")
        for ids in (owner[k:k+65536], neighbour[k:k+65536]):
            np.minimum.at(lo, ids, low[:len(ids)])
            np.maximum.at(hi, ids, high[:len(ids)])
    span = hi.max(0)-lo.min(0)
    volume = np.prod(hi-lo, axis=1)
    if (np.any(lo >= hi) or not np.allclose((hi-lo)[:, 2], span[2])
            or not np.isclose(volume.sum(), np.prod(span), rtol=1e-8)):
        raise ValueError("cell volume")
    centers = ((hi+lo)/2-lo.min(0))/span
    ij = np.floor(20*centers[:, :2]).astype(int)
    ids = ij[:, 0]*20+ij[:, 1]
    denom = np.bincount(ids, weights=volume)
    if len(denom) != 400 or denom.min() <= 0:
        raise ValueError("unresolved cells")
    def project(v):
        return (np.bincount(ids, weights=v*volume)/denom).reshape(20, 20)
    return project, dict(cells=int(n), lo=lo.min(0).tolist(), hi=hi.max(0).tolist(),
                         geometry=sha(centers.astype("<f8").tobytes()))


def hamburg(root):
    f = archive(root, "uhh27.zip")
    with zipfile.ZipFile(f) as z:
        for ra, steps in (("Ra1e8", 15), ("Ra1e9", 9)):
            folder = "RBC/"+ra+"/"
            project, meta = geometry(z, folder)
            items = sorted((float(k.split("/")[2]), k) for k in z.namelist()
                           if k.startswith(folder) and k.endswith("/T"))
            if len(items) != steps:
                raise ValueError("unexpected timeline")
            t = np.array([v for v, _ in items])
            a = np.asarray([project((foam(z.read(k), "T")-268.15)/10) for _, k in items])
            index = np.arange(steps-6)[:, None]+np.arange(7)
            key = "Hamburg"+ra
            deposit(root/"records", key, a[index], [f"{key}-{j}" for j in range(len(index))],
                    t[index], **meta, source=json.loads((root/"uhh27.zip.json").read_bytes()))
            print(key, meta, flush=True)


def schanzer(root):
    f = spectral(root)
    with h5py.File(f, "r") as h:
        x, z, t = (h[k][()] for k in ("x", "z", "sim_time"))
        if (not np.allclose(x, np.arange(256)/32) or z.shape != (64,) or
                np.min(np.diff(z)) <= 0 or t.shape != (135,) or
                h["theta"].shape != (135, 256, 64) or not 0 < z[0] < z[-1] < 1):
            raise ValueError("spectral data")
        q = np.eye(20)[np.floor(20*z).astype(int)].T
        q *= np.diff(np.r_[0, .5*(z[:-1]+z[1:]), 1])[None]
        q /= q.sum(1, keepdims=True)
        a = uniform(256)@h["theta"][()]@q.T
    index = np.arange(133).reshape(19, 7)
    deposit(root/"records", "Spectral", a[index], [f"Spectral-{j}" for j in range(19)],
            t[index], source=json.loads((root/"spectral.json").read_bytes()))


def laboratory(root):
    f = archive(root, "crawford.h5")
    with h5py.File(f, "r") as h:
        mask = h["mask"][()] != 0
        a = h["temperature"]
        t = h["timestamps"][()]
        if (a.shape != (9373, 20593) or mask.shape != (192, 256) or
                h.attrs["unit"] != "celsius" or t.shape != (9373,) or mask.sum() != 20593):
            raise ValueError("laboratory metadata")
        ids = np.full(mask.shape, -1)
        ids[mask] = np.arange(mask.sum())
        crop = ids[46:146, 73:173]
        if crop.min() < 0 or len(np.unique(crop)) != 10000:
            raise ValueError("incomplete field of view")
        q = uniform(100)
        streams = []
        for i in range(0, len(t), 100):
            v = a[i:i+100, :][:, crop]
            streams.append((q@(v.astype(float)/100))@q.T)
        b = np.concatenate(streams)
    index = np.arange(9373).reshape(1339, 7)
    deposit(root/"records", "Infrared", b[index], [f"Infrared-{j}" for j in range(1339)],
            t[index], mask=sha(mask.tobytes()), order="row major assumption",
            source=json.loads((root/"crawford.h5.json").read_bytes()))


if __name__ == "__main__":
    base = Path(sys.argv[1])
    for fn in (schanzer, hamburg, laboratory):
        fn(base)
        print("checked", fn.__name__, flush=True)
