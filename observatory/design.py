"""Source-only design of 15 fixed exterior stations for H10.

Replay from the checkout with python -B -m observatory.design ../work/h10_data.
Only the source directory is opened for input. The held-out family has no
effect on its layout. The Maze panel uses the Acoustic file as-is.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import time

if __name__ == "__main__":
    for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_var] = "1"

import numpy as np
from evolve.panel import MASK

MASK_OUT = np.ones((20, 20), dtype=bool)
MASK_OUT[5:15, 5:15] = False
SITES = np.argwhere(MASK_OUT).astype(np.int64)
KEYS = ("H9", "Farthest", "Random", "PODQR", "Variance", "Target")
BUDGET = 15
RIDGE = 0.1
DOMAINS = ("Acoustic", "RB", "CFD")


def _check(sites):
    sites = np.asarray(sites)
    if (sites.shape != (BUDGET, 2) or sites.dtype.kind not in "iu"
            or np.any(sites < 0) or np.any(sites >= 20)
            or not MASK_OUT[tuple(sites.T)].all()
            or len(np.unique(sites, axis=0)) != BUDGET):
        raise ValueError("expected 15 distinct exterior integer sites")
    return sites


def read(x, coords):
    """Read [trajectory,5,15] in the supplied site order. No other cells enter."""
    x = np.asarray(x)
    if x.ndim != 4 or x.shape[1:] != (5, 20, 20):
        raise ValueError("expected five 20 by 20 frames per trajectory")
    i, j = _check(coords).T
    z = x[:, :, i, j]
    if not np.isfinite(z).all():
        raise ValueError("non-finite reading")
    return z


def _center(y, n):
    y = np.asarray(y)
    if y.shape not in ((n, 2, 100), (n, 2, 10, 10)):
        raise ValueError("expected two future 10 by 10 fields")
    q = y.reshape(n, 2, 10, 10)[:, :, 3:7, 3:7].astype("f8")
    if not np.isfinite(q).all():
        raise ValueError("non-finite center targets")
    return (q[:, 1] - q[:, 0]).reshape(n, 16)


def _normalize(z):
    z = np.asarray(z, dtype="f8")
    offset = z[:, -1].mean(1)
    z = z - offset[:, None, None]
    scale = np.sqrt(np.mean(z*z, (1, 2))).clip(1e-8)
    return z / scale[:, None, None], scale


def _domains(domains, n):
    ids = np.asarray(domains, dtype=str) if domains is not None else np.repeat("all", n)
    if ids.shape != (n,) or n == 0:
        raise ValueError("one source-domain id per example required")
    return ids


def _argbest(scores, used):
    scores = np.array(scores, dtype="f8", copy=True)
    scores[used] = -np.inf
    m = np.max(scores)
    if not np.isfinite(m):
        raise ValueError("invalid design criterion")
    # Avoid choosing a different D4-equivalent site for round-off differences.
    return int(np.flatnonzero(scores >= m - 1e-10 * max(1., abs(m)))[0])


def _farthest():
    # Anchor at the first H9 site. All exterior stations are then eligible.
    d2 = ((SITES[:, None] - SITES[None])**2).sum(2)
    chosen = [int(np.flatnonzero(MASK[MASK_OUT])[0])]
    for _ in range(BUDGET - 1):
        chosen.append(_argbest(d2[chosen].min(0), chosen))
    return chosen


def _podqr(z):
    # Pivoted Gram-Schmidt on the first 15 exterior spatial POD modes.
    snapshots = z.reshape(-1, len(SITES))
    _, vectors = np.linalg.eigh(snapshots.T @ snapshots)
    rows = vectors[:, -BUDGET:].copy()
    chosen = []
    for _ in range(BUDGET):
        j = _argbest((rows*rows).sum(1), chosen)
        chosen.append(j)
        q = rows[j] / max(1e-14, np.linalg.norm(rows[j]))
        rows -= (rows @ q)[:, None] * q
    return chosen


def _blocks(g):
    """All five by five diagonal blocks of a station-major matrix."""
    i = np.arange(len(SITES))
    return g.reshape(len(i), 5, len(i), 5)[i, :, i, :]


def _variance(g):
    # Greedy log determinant under independent equal reading noise.
    chosen = []
    diag = _blocks(g)
    for _ in range(BUDGET):
        j = _argbest(np.linalg.slogdet(diag)[1], chosen)
        chosen.append(j)
        if len(chosen) == BUDGET:
            break
        sl = slice(5*j, 5*j+5)
        c = g[:, sl]
        update = np.linalg.solve(np.linalg.cholesky(diag[j]), c.T).T
        g -= update @ update.T
        diag = _blocks(g)
    return chosen


def _symmetries():
    # Apply the same square-grid relabeling to each exterior history and target.
    ext = np.zeros((20, 20), dtype=np.int64)
    ext[MASK_OUT] = np.arange(len(SITES))
    dst = np.arange(16).reshape(4, 4)
    for k in range(4):
        a, b = np.rot90(ext, k), np.rot90(dst, k)
        yield a[MASK_OUT], b.ravel()
        yield a[:, ::-1][MASK_OUT], b[:, ::-1].ravel()


def _moments(z, d, domains, idx):
    """Equally weighted systems. D4 is applied after splitting by trajectory."""
    levels = np.unique(domains[idx])
    rows, response = [], []
    for key in levels:
        chosen = idx[domains[idx] == key]
        weight = 1. / np.sqrt(len(levels) * len(chosen) * 8)
        u = z[chosen] * weight
        v = d[chosen] * (weight / max(1e-8, np.sqrt((d[chosen]**2).mean())))
        for f, t in _symmetries():
            rows.append(u[:, :, f].transpose(0, 2, 1).reshape(len(chosen), -1))
            response.append(v[:, t])
    a = np.concatenate(rows)
    return a.T @ a, a.T @ np.concatenate(response)


def _candidate_gain(train, test, chosen):
    """Held-out squared-error reduction for adding each block to refit ridge.

    For a station c and chosen stations S, the refit changes predictions by
    (X_c - X_S P_c) W_c, where P=G_SS^-1 G_S: and W is obtained by Schur
    complement. Only within-station validation covariance blocks are needed.
    """
    g, h = train
    v, r = test
    schur, valid = _blocks(g), _blocks(v)
    rhs, cross = h, r
    if chosen:
        s = (5*np.array(chosen)[:, None] + np.arange(5)).ravel()
        gs, vs = g[s], v[s]
        sol = np.linalg.solve(gs[:, s], np.column_stack([h[s], gs]))
        b, p = sol[:, :16], sol[:, 16:]
        def local(a, c):
            return (a.T.reshape(-1, 5, len(s))
                    @ c.T.reshape(-1, 5, len(s)).transpose(0, 2, 1))
        schur -= local(gs, p)
        rhs = h - gs.T @ b
        vr = local(vs, p)
        valid += local(p, vs[:, s] @ p) - vr - vr.transpose(0, 2, 1)
        cross = r - vs.T @ b - p.T @ (r[s] - vs[:, s] @ b)
        # Already-used candidates are singular and will be excluded.
        schur[chosen] = np.eye(5)
    coeff = np.linalg.solve(schur, rhs.reshape(-1, 5, 16))
    improvement = 2*cross.reshape(-1, 5, 16) - valid @ coeff
    return np.sum(coeff * improvement, axis=(1, 2)) / 16


def _target(z, d, domains, seed):
    rng = np.random.default_rng(seed)
    split = np.zeros(len(z), dtype=bool)
    for system in np.unique(domains):
        indices = np.flatnonzero(domains == system)
        if len(indices) < 2:
            raise ValueError("need at least two training trajectories per source")
        split[rng.permutation(indices)[::2]] = True
    moments = [_moments(z, d, domains, np.flatnonzero(mask)) for mask in (split, ~split)]
    pairs = []
    for i in range(2):
        g, h = moments[i]
        gram = g.copy()
        gram.flat[::len(g)+1] += RIDGE
        pairs.append(((gram, h), moments[1-i]))
    chosen = []
    for _ in range(BUDGET):
        scores = sum(_candidate_gain(a, b, chosen) for a, b in pairs) / 2
        chosen.append(_argbest(scores, chosen))
    return chosen


def layouts(x, y, domains=None, seed=129):
    """Return six fixed 15-site designs from source training examples alone."""
    x = np.asarray(x)
    if x.ndim != 4 or x.shape[1:] != (5, 20, 20):
        raise ValueError("expected five 20 by 20 frames per trajectory")
    obs = x[:, :, MASK_OUT]
    if not np.isfinite(obs).all():
        raise ValueError("non-finite exterior values")
    z, scale = _normalize(obs)
    d = _center(y, len(x)) / scale[:, None]
    ids = _domains(domains, len(x))
    flat = z.transpose(0, 2, 1).reshape(len(z), -1)
    gram = flat.T @ flat / len(z)
    gram.flat[::len(gram)+1] += RIDGE
    idx = dict(H9=np.flatnonzero(MASK[MASK_OUT]), Farthest=_farthest(),
               Random=np.random.default_rng(seed).choice(len(SITES), BUDGET, replace=False),
               PODQR=_podqr(z), Variance=_variance(gram), Target=_target(z, d, ids, seed))
    return {key: _check(SITES[np.sort(v)]) for key,v in idx.items()}


def diagnose(layouts, x_train, y_train, x_val, y_val, train_domains=None, val_domains=None):
    """Fixed pooled ridge from the selected 75 readings. No validation refit."""
    train_ids = _domains(train_domains, len(x_train))
    val_ids = _domains(val_domains, len(x_val))
    if not set(val_ids) <= set(train_ids):
        raise ValueError("expected source validation domains")
    train_d = _center(y_train, len(x_train))
    target = _center(y_val, len(x_val))
    rows = []
    for key, sites in layouts.items():
        z, scale = _normalize(read(x_train, sites))
        q, val_scale = _normalize(read(x_val, sites))
        a = z.reshape(len(z), -1)
        b = train_d / scale[:, None]
        weights = np.linalg.solve(a.T @ a + RIDGE * len(z) * np.eye(75), a.T @ b)
        pred = (q.reshape(len(q), -1) @ weights) * val_scale[:, None]
        err = np.sqrt(((pred-target)**2).mean(1))
        hold = np.sqrt((target**2).mean(1))
        for task in np.unique(val_ids):
            selected = val_ids == task
            e, h = float(err[selected].mean()), float(hold[selected].mean())
            rows.append(dict(layout=key, source_domain=str(task), count=int(selected.sum()),
                             ridge_rmse=e, hold_rmse=h,
                             gain_vs_hold_pct=100*(1-e/h) if h > 0 else None))
    return rows


def _load(root, manifest, sources, split):
    x, y, domains, groups = [], [], [], set()
    for task in sources:
        key = f"{task}.{split}.npz"
        raw = (root/key).read_bytes()
        pin = manifest[key]
        if sha256(raw).hexdigest() != pin["sha256"] or pin["task"] != task:
            raise ValueError("changed source file " + key)
        with np.load(BytesIO(raw), allow_pickle=False) as a:
            g = a["group"].tolist()
            if (g != pin["group"] or len(g) != pin["count"] or len(set(g)) != len(g)
                    or groups.intersection(g) or len(a["x"]) != len(g) or len(a["y"]) != len(g)):
                raise ValueError("incorrect source groups " + key)
            groups.update(g)
            x.append(a["x"])
            y.append(a["y"])
            domains.extend([task]*len(g))
    return np.concatenate(x), np.concatenate(y), np.asarray(domains), groups


def _save(path, content):
    b = (json.dumps(content, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != b:
            raise ValueError("refusing to replace " + str(path))
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(b)


def replay(root):
    source = root/"source"
    manifest = json.loads((source/"manifest.json").read_bytes())
    report = {}
    for fold in DOMAINS:
        start = time.perf_counter()
        sources = [t for t in DOMAINS if t != fold]
        x, y, ids, groups = _load(source, manifest, sources, "train")
        bundle = layouts(x, y, ids)
        output = root/"layouts"/(fold+".json")
        _save(output, {name: coords.tolist() for name,coords in bundle.items()})
        v, w, vi, vg = _load(source, manifest, sources, "val")
        if groups.intersection(vg):
            raise ValueError("overlapping source splits")
        rows = diagnose(bundle, x, y, v, w, ids, vi)
        report[fold] = dict(sources=sources, seed=129, ridge=RIDGE, train=len(x), val=len(v),
                            layout_sha256=sha256(output.read_bytes()).hexdigest(),
                            sources_sha256={k:manifest[k]["sha256"] for k in manifest
                                            if manifest[k]["task"] in sources},
                            diagnostics=rows)
        print(fold, len(bundle), "designs in", round(time.perf_counter()-start, 3),
              "s", report[fold]["layout_sha256"], flush=True)
    _save(root/"design_val.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    replay(parser.parse_args().root)
