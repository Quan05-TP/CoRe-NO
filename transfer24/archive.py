"""Curator operations for the wave archives.

No simulator, parameter, time or grouping metadata are supplied to a reader.
"""
from pathlib import Path
import json
import sys
import h5py
import numpy as np
from observatory.h15.ranges import sha, npfile, write
from . import download as D

WAVES = ("Wave-Layer", "Wave-Gauss")
FIRST = 9492
SIZE = 240
OFFSETS = tuple(range(FIRST - 7008, FIRST - 7008 + SIZE))
CUT = 27


def doc(path):
    return json.loads(path.read_bytes())


def masked(series):
    # [cases,15,20,20] must include both future frames.
    if series.ndim != 4 or series.shape[1:] != (15, 20, 20) or not np.isfinite(series).all():
        raise ValueError("observation grid")
    from observatory.h22 import bank
    grid = np.array(doc(Path(bank.__file__).with_name("geometry.json"))["grid"])
    i,j,t = grid.T
    if not (np.isin(t, np.arange(-12, 1)).all() and
            ((i < 5) | (i >= 15) | (j < 5) | (j >= 15)).all()):
        raise ValueError("interior leakage")
    f = series.astype("<f4")
    y = np.diff(f[:, -7:, 5:15, 5:15], axis=1)
    f[:, :, 5:15, 5:15] = 0.
    x = np.ascontiguousarray(f[:, 12+t, i, j])
    if x.shape != (len(f), 124):
        raise ValueError("dimensions")
    return x, y


def save(root, name, index, x, y, **meta):
    path = root/name
    if x.shape != (len(y), 124) or y.shape[1:] != (6, 10, 10):
        raise ValueError("shapes")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite")
    a = path/"cache"/f"{index}.npz"
    b = path/"reference"/f"{index}.npz"
    npfile(a, x=x)
    npfile(b, delta=y)
    write(path/"proof"/f"{index}.json", dict(index=index, n=len(y), input=sha(a.read_bytes()),
                                            response=sha(b.read_bytes()), **meta))


def load_zebra(root, source, seen, previous):
    from ident.panels import coarsen
    file = root/"raw"/(source+".h5")
    url, n, pin = D.PINS[source]
    if file.stat().st_size != n or D.digest(file) != pin:
        raise ValueError(source)
    with h5py.File(file, "r") as h:
        if len(h) != 1 or not isinstance(h.get(next(iter(h)), getlink=True), h5py.HardLink):
            raise ValueError("group")
        f = h[next(iter(h))]
        if set(f) != {"states", "bc", "ic", "c", "k", "seed"}:
            raise ValueError("expected fields")
        for key in f:
            if not isinstance(f.get(key, getlink=True), h5py.HardLink):
                raise ValueError("external link")
            if not isinstance(f[key], h5py.Dataset) or f[key].external or f[key].is_virtual:
                raise ValueError("storage")
        z = f["states"]
        count = 120 if source == "Extreme" else 1200
        if z.shape != (count, 2, 64, 64, 30) or z.dtype != np.float32:
            raise ValueError("states")
        params = np.column_stack((f["c"][:], f["k"][:]))
        uniq, index, sizes = np.unique(params, axis=0, return_inverse=True, return_counts=True)
        if not np.isfinite(uniq).all() or np.any(sizes != 10):
            raise ValueError("groups")
        if set(f["bc"][:]) != {b"dirichlet"} or set(f["ic"][:]) != {b"gaussian"}:
            raise ValueError("channels")
        initial = [sha(z[j, 0, :, :, 0].tobytes()) for j in range(count)]
        if len(set(initial)) != len(initial):
            raise ValueError("repeated start within archive")
        dropped = {int(index[j]) for j, p in enumerate(initial) if p in seen}
        collided = len(set(initial)&seen)
        if source == "DampedVal":
            dropped.add(int(index[0]))
        entries = []
        for i in range(len(uniq)):
            ids = np.flatnonzero(index == i)
            v = []
            for j in ids:
                a = z[j, 0].transpose(2, 0, 1)
                if np.any(z[j, 1, :, :, 0]) or a[0].min() < -1.e-6 or a[0].max() <= .01:
                    raise ValueError("channels")
                v.append(coarsen(a[CUT-12:CUT+3]))
            x, y = masked(np.stack(v))
            save(root/"sealed", source, i, x, y, initial=[initial[j] for j in ids],
                 rows=ids.tolist(), eligible=i not in dropped, source_sha=pin, cut=CUT)
            entries.append(dict(cluster=i, rows=ids.tolist(), param=uniq[i].tolist()))
    seen.update(initial)
    settings = {tuple(p) for p in uniq.tolist()}
    report = dict(source=source, pin=pin, clusters=len(uniq), previous_settings=len(settings&previous),
                  dropped=sorted(dropped), prior_initial_hits=collided, rows=count, unique=len(set(initial)),
                  eligible=count-10*len(dropped), extreme_min=uniq.min(0).tolist(),
                  extreme_max=uniq.max(0).tolist())
    write(root/"sealed"/source/"archive.json", dict(**report, entries=entries))
    print(report, flush=True)
    previous.update(settings)


def zebra(root, work, one=False):
    p = work/"h21"/"Damped"/"cohort.json"
    if sha(p.read_bytes()) != "3935f532cb0824d10fe5ba537e95d5c06dbc6f7c9664d1d2d4523622d4a08164":
        raise ValueError("H21 roster")
    old = doc(p)
    seen = {v["initial"] for v in old["entries"]}
    previous = {tuple(u) for u in old["groups"]}
    if len(seen) != 1200 or len(previous) != 120:
        raise ValueError("H21 size")
    load_zebra(root, "Extreme", seen, previous)
    if not one:
        load_zebra(root, "DampedVal", seen, previous)


def pde(root, work, threads):
    from observatory.h19 import pdegym as P
    from observatory.h20.collect import parallel
    old = set()
    raw = root/"sealed"
    for k in WAVES:
        for p in (work/"h19"/k/"training").glob("*.npz"):
            with np.load(p, allow_pickle=False) as f:
                old.add(str(f["initial"]))
        for top in (work/"h19", work/"h20", root.parent/"CoReNO-H22"/"sealed",
                    root.parent/"CoReNO-H23"/"sealed"):
            for f in (top/k/"proof").glob("*.json"):
                old.add(doc(f)["initial"])
    if len(old) != 1816:
        raise ValueError(("previous starts", len(old)))
    for k in WAVES:
        file = raw/k/"shard.json"
        if not file.exists():
            tab = P.catalogue(raw, k, OFFSETS)
            write(file, dict(path=P.url(k), size=P.PDE[k][2], table=tab))
        positions = P.catalogue(raw, k)
        if sorted(map(int, positions)) != list(OFFSETS):
            raise ValueError("addresses")
        if len(set(t for g in positions.values() for t in g)) != P.PDE[k][1]*SIZE:
            raise ValueError("chunk overlap")
        parallel(OFFSETS, lambda i:P.sample(raw, k, i), threads)
        new = set()
        for i in OFFSETS:
            r = doc(raw/k/"proof"/f"{i}.json")
            if r["initial"] in old | new or r["global_id"] != 7008+i:
                raise ValueError(("overlap", k, i))
            new.add(r["initial"])
        print(k, len(old), len(new), flush=True)
        old |= new


if __name__ == "__main__":
    stage, home, work = sys.argv[1:4]
    if stage == "pde":
        pde(Path(home), Path(work), int(sys.argv[4]))
    elif stage in ("zebra", "extreme"):
        zebra(Path(home), Path(work), one=stage=="extreme")
    else:
        raise ValueError(stage)
