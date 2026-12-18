"""Geo-FNO elasticity, single-node registration for an annular inpainting task.

    python -m ident.solid --out DATA_DIR

The computational square unwraps the material around a central void. Its
center is a region of material, not the physical center of the specimen.
Each pixel copies a distinct original stress value. No stress interpolation,
padding, normalization or selection by response is performed. The first
1000 and last 200 objects follow the authors' train/test partition. We use a
development subset of those first 1000. This is a custom reconstruction task.

Paper https://arxiv.org/abs/2207.05209
Original split https://github.com/neuraloperator/Geo-FNO/blob/main/elasticity/elas_geofno_v2.py
Public file pins https://huggingface.co/datasets/asatheesh/PICore/commit/e17d0ec00cde4ab7bd8e45b7bebd6be375f682d0
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import urllib.request

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


TASK = "Solid"
BASES = (
    "https://hf-mirror.com/datasets/asatheesh/PICore/resolve/main/original_data/",
    "https://huggingface.co/datasets/asatheesh/PICore/resolve/main/original_data/",
    "https://huggingface.co/datasets/kmario23/standard-pde-benchmark/resolve/main/elasticity/Meshes/",
)
PINS = {
    "XY": (31104080, "29c615b7c8b0ef94252e4def4cd9999653b8759104619eb728b91a1cac5b665f"),
    "sigma": (15552080, "eb8102b580001bab80ee99bfc33289f727491e1d8edab2a4a94abc37a348fa1a"),
}
SPLITS = {"train": (0, 768), "val": (768, 896), "test": (1800, 2000)}
N = 20
AXIS = (np.arange(N)+.5)/N
GRID = np.stack(np.meshgrid(AXIS, AXIS, indexing="ij"), axis=-1).reshape(-1, 2)


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _download(root, key):
    name = f"Random_UnitCell_{key}_10.npy"
    size, sha = PINS[key]
    path = root / name
    stamp = dict(name=name, size=size, sha256=sha)
    if path.exists():
        if path.is_symlink() or path.stat().st_size != size or _hash(path.read_bytes()) != sha:
            raise ValueError("wrong cached archive " + name)
        return path, dict(stamp, source="verified cache")
    failures = []
    for base in BASES:
        try:
            request = urllib.request.Request(base+name, headers={"User-Agent": "GeoFNO-data/1.0"})
            with urllib.request.urlopen(request, timeout=90) as stream:
                raw = stream.read(size+1)
            if len(raw) != size or _hash(raw) != sha:
                raise ValueError("size or SHA256 mismatch")
        except (OSError, ValueError) as err:
            failures.append((base, type(err).__name__))
            continue
        with path.open("xb") as stream:
            stream.write(raw)
        print(name, sha, flush=True)
        return path, dict(stamp, source=base+name)
    raise RuntimeError(f"download failed for {name} {failures}")


def chart(xy):
    """Radial fraction and counterclockwise square-perimeter fraction."""
    d = xy-.5
    z = np.max(abs(d), axis=1)
    if not np.isfinite(xy).all() or (z <= 0).any() or (z > .5).any():
        raise ValueError("invalid material geometry")
    x, y = (d/z[:, None]).T
    # The cut in the unwrapped domain is at the midpoint of the left side.
    p = np.where(abs(x) >= abs(y), np.where(x > 0, 4+y, (-y) % 8),
                 np.where(y > 0, 6-x, 2+x))/8.
    r = np.linalg.norm(d, axis=1)
    wall = .5*r/z
    # Infer the inner envelope using geometry alone, with periodic seams.
    k = 32
    low = np.full(k, np.inf)
    np.minimum.at(low, (p*k).astype(int) % k, r)
    if not np.isfinite(low).all():
        raise ValueError("insufficient angular coverage")
    inner = np.interp(p, (np.arange(k)+.5)/k, low, period=1.)
    if not (wall > inner).all():
        raise ValueError("invalid inner envelope")
    return np.column_stack((np.clip((r-inner)/(wall-inner), 0., 1.), p))


def _center(uv):
    return ((uv >= .25) & (uv < .75)).all(1)


def indices(xy):
    """Minimum-distance assignment with independent support and target pools."""
    uv = chart(xy)
    src_mask, dst_mask = _center(uv), _center(GRID)
    result = np.full(N*N, -1, dtype=np.intp)
    for inner in (True, False):
        src = np.flatnonzero(src_mask == inner)
        dst = np.flatnonzero(dst_mask == inner)
        cost = cdist(GRID[dst], uv[src], metric="sqeuclidean")
        i, j = linear_sum_assignment(cost)
        result[dst[i]] = src[j]
    if ((result < 0).any() or len(np.unique(result)) != N*N or
            len(np.unique(xy[result], axis=0)) != N*N or
            not np.array_equal(src_mask[result], dst_mask)):
        raise ValueError("registered point missing, repeated or in wrong region")
    return result.reshape(N, N)


def prepare(out):
    out = Path(out)
    raw = out / "raw_solid"
    raw.mkdir(exist_ok=True, parents=True)
    names = [f"{TASK}.{split}.npz" for split in SPLITS] + [TASK+".source.json"]
    if any((out / name).exists() for name in names):
        raise FileExistsError("existing Solid outputs")
    source = dict(task=TASK, paper="https://arxiv.org/abs/2207.05209",
                  original="https://github.com/neuraloperator/Geo-FNO/blob/main/elasticity/elas_geofno_v2.py",
                  pins="https://huggingface.co/datasets/asatheesh/PICore/commit/e17d0ec00cde4ab7bd8e45b7bebd6be375f682d0",
                  bases=BASES, files={}, splits={}, code_sha256=_hash(Path(__file__).read_bytes()),
                  quantity="Geo-FNO scalar stress in original units",
                  coordinates="radial fraction from hole to wall, square perimeter from left midpoint",
                  registration="one original sample per pixel, separate inner and outer assignments",
                  center="rows and columns [5,15) in unwrapped coordinates",
                  grouping="SHA256 of lexicographically sorted original mesh coordinates",
                  protocol="custom spatial reconstruction, train/val from first 1000, final 200 test")
    files = {}
    for key in PINS:
        files[key], source["files"][key] = _download(raw, key)
    xy = np.load(files["XY"], allow_pickle=False, mmap_mode="r")
    sigma = np.load(files["sigma"], allow_pickle=False, mmap_mode="r")
    if xy.shape != (972, 2, 2000) or sigma.shape != (972, 2000):
        raise ValueError("unexpected Geo-FNO source axes")
    seen = set()
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for split, (lo, hi) in SPLITS.items():
            groups, ids = [], []
            for i in range(lo, hi):
                points = xy[:, :, i]
                ordered = points[np.lexsort((points[:, 1], points[:, 0]))]
                group = TASK+"-"+_hash(ordered.astype("<f8", copy=False).tobytes())
                if group in seen:
                    raise ValueError("duplicate geometry across objects")
                seen.add(group)
                groups.append(group)
                ids.append(indices(points))
            ids = np.stack(ids)
            # Access only the selected values for packaging and a finite check.
            field = sigma[ids, np.arange(lo, hi)[:, None, None]].astype("f4")
            if field.shape != (hi-lo, N, N) or not np.isfinite(field).all():
                raise ValueError("invalid selected field")
            path = stage / f"{TASK}.{split}.npz"
            np.savez(path, field=field, group=np.asarray(groups))
            source["splits"][split] = dict(indices_half_open=[lo, hi], shape=list(field.shape),
                mapping_sha256=_hash(ids.astype("<i4").tobytes()), sha256=_hash(path.read_bytes()))
            print(path.name, field.shape, flush=True)
        (stage / names[-1]).write_text(json.dumps(source, indent=2, sort_keys=True)+"\n", encoding="utf8")
        for name in names:
            (stage / name).rename(out / name)
    return source


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    prepare(cli.parse_args().out)
