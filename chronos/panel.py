"""Shared geometry. No target-domain labels or normalization statistics."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


FAMILIES = ("CFD", "Acoustic", "RB")
LAYOUTS = ("three", "one", "small")
GRID = np.indices((20, 20)).reshape(2, -1).T
CENTER = np.arange(400).reshape(20, 20)[5:15, 5:15].ravel()


def indices(layout):
    if layout not in LAYOUTS:
        raise ValueError(layout)
    # A near ring and a far ring. Keep the exact sparse panel nested
    # within the snapshot panel. All sites are defined without field data.
    sites = [(4, 4), (4, 7), (4, 10), (4, 13),
             (1, 2), (1, 7), (1, 12)]
    pick = []
    for i, j in sites[:6]:
        for _ in range(4):
            pick.append(i*20+j)
            i, j = j, 19-i
    pick.append(32)
    allowed = np.ones(400, bool)
    allowed[CENTER] = False
    if layout == "one":
        while len(pick) < 75:
            dist = ((GRID[:, None]-GRID[pick])**2).sum(-1).min(1)
            pick.append(int(np.argmax(np.where(allowed, dist, -1))))
    assert len(set(pick)) == len(pick) and allowed[pick].all()
    return np.sort(pick)


def mask(layout):
    m = np.zeros(400, bool)
    m[indices(layout)] = True
    return m.reshape(20, 20)


@lru_cache(None)
def harmonic(layout):
    ids = indices(layout)
    a = (np.abs(GRID[:,None]-GRID).sum(-1)==1).astype(float)
    free = np.setdiff1d(np.arange(400), ids)
    lap = np.diag(a.sum(1))-a
    h = np.linalg.solve(lap[free][:,free], a[free][:,ids])
    return h[np.searchsorted(free,CENTER)].T


def export(raw, public, tasks):
    """Run once in a separate process before training. Do not export test y."""
    public = Path(public)
    public.mkdir(parents=True, exist_ok=True)
    pins = {}
    for t in tasks:
        meta = json.loads((Path(raw)/f"{t}.source.json").read_bytes())
        groups = set()
        for split in ("train", "val", "test"):
            name = f"{t}.{split}.npz"
            path = Path(raw)/name
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha != meta["splits"][split]["sha256"]:
                raise ValueError(name)
            with np.load(path, allow_pickle=False) as data:
                x, ids = data["x"], data["group"].tolist()
                if len(set(ids)) != len(x) or groups.intersection(ids):
                    raise ValueError("duplicate trajectory "+name)
                groups.update(ids)
                if (x.shape != (len(ids),3,20,20) or not np.isfinite(x).all()
                        or np.any(x[:,:,5:15,5:15])):
                    raise ValueError("invalid exterior "+name)
                args = {"x":x}
                if split != "test":
                    args["y"] = data["y"]
                np.savez(public/name, **args)
            pins[name] = [sha, hashlib.sha256((public/name).read_bytes()).hexdigest()]
    (public/"manifest.json").write_text(json.dumps(pins, sort_keys=True, indent=2)+"\n")


def encode(x, layout):
    frames = 3 if layout == "three" else 1
    z = x[:,-frames:].reshape(len(x),frames,400)[:,:,indices(layout)].astype(np.float64)
    mean = z[:,-1].mean(1,keepdims=True)
    scale = np.sqrt(((z-mean[:,None])**2).mean((1,2)))[:,None].clip(min=1.e-8)
    fields = np.zeros((len(x),frames,400), np.float32)
    fields[:,:,indices(layout)] = (z-mean[:,None])/scale[:,None]
    return fields.reshape(len(x),frames,20,20), mean, scale


def fetch(public, target, layout, split):
    if target not in FAMILIES+("RBv",) or split not in ("train","val","test"):
        raise ValueError((target,split))
    sources = ([target] if split=="test" or target=="RBv"
               else [t for t in FAMILIES if t!=target])
    items, labels = [], []
    for t in sources:
        with np.load(Path(public)/f"{t}.{split}.npz",allow_pickle=False) as f:
            items.append(f["x"])
            if split!="test":
                labels.append(f["y"])
            elif set(f.files)!={"x"}:
                raise ValueError("export the label-free panel first")
    x, mean, scale = encode(np.concatenate(items),layout)
    if target=="RBv":
        # Buoyancy has different units from velocity. No residual path.
        mean, scale = np.zeros_like(mean), np.ones_like(scale)
    if split=="test":
        return x, mean, scale
    return x, ((np.concatenate(labels)-mean)/scale).astype(np.float32)


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("raw")
    p.add_argument("public")
    p.add_argument("--tasks",nargs="+", default=list(FAMILIES)+["RBv"])
    a = p.parse_args()
    export(a.raw, a.public, a.tasks)
