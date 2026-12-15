"""Independent full-domain TwinPaths finite-volume generator.

Use python -m atlas.twins --root DATA --workers 4. --tiny is a smoke
fixture only. Numerical fields are never supplied as external inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.sparse import linalg as sla

njit = None
if os.environ.get("ATLAS_ADI_SCIPY")!="1":
    try:
        from numba import njit
    except (ImportError, AttributeError, OSError):
        pass


def _field(seed, x, y, layout, world, topology, continuous):
    """Continuous hidden medium. Uses no FV size or learned partition."""
    rng = np.random.default_rng(seed)
    a, b, angle = rng.uniform(-.35, .35, 3)
    x, y = x-.5, y-.5
    p = layout*(np.cos(angle)*x - np.sin(angle)*y) + a
    r = layout*(np.sin(angle)*x + np.cos(angle)*y) + b
    s = 1-2*world
    if continuous:
        h = np.zeros_like(p)
        for fx, fy, phase in rng.uniform(-1., 1., (12, 3)):
            h += np.sin(2*np.pi*(fx*p+s*fy*r+phase))
        h /= np.sqrt(6.)
        k = .5+.5*np.tanh(h)
    else:
        # Smooth meandering layers. A new crossing family produces loops in OOD.
        c = r - s*.27*np.sin(np.pi*p + b) - .08*np.cos(2*np.pi*p+a)
        k = np.exp(-7*np.sin(np.pi*c)**2)
        h = s*np.sin(np.pi*c)*np.cos(np.pi*p)
        if topology:
            branch = p + s*.33*np.cos(np.pi*r)
            k = 1.-(1.-k)*(1.-np.exp(-7*np.sin(np.pi*branch)**2))
            h = .6*h + .4*np.cos(np.pi*branch)
    return k, h


def _bins(x, count):
    if x.size % count == 0:
        return x.reshape(count, -1).mean(1)
    if count % x.size == 0:
        return np.repeat(x, count//x.size)
    raise ValueError("mesh and sensor intervals do not align")


def _smooth(a, b):
    return 2*a*b/(a+b)


def _cg(A, rhs):
    """CG with a symmetric geometric V-cycle. Bottom level uses exact LU."""
    if len(rhs) <= 128**2:
        return sla.spsolve(A, rhs)
    levels = []
    mat = A
    while mat.shape[0] > 32**2:
        n = round(mat.shape[0]**.5)
        i = np.arange(n)
        j = i//2
        jj = np.clip(j+2*(i%2)-1, 0, n//2-1)
        p = sp.csr_matrix((np.repeat([.75, .25], n), (np.tile(i, 2), np.r_[j, jj])),
                          shape=(n, n//2))
        P = sp.kron(p, p, format="csr")
        R = P.T.tocsr()
        levels.append((mat, .65/mat.diagonal(), P, R))
        mat = (R @ mat @ P).tocsr()
    lu = sla.splu(mat.tocsc())

    def cycle(b, i=0):
        if i == len(levels):
            return lu.solve(b)
        L, w, P, R = levels[i]
        v = w*b
        v += w*(b-L @ v)
        v += P @ cycle(R @ (b-L @ v), i+1)
        for _ in range(2):
            v += w*(b-L @ v)
        return v
    M = sla.LinearOperator(A.shape, matvec=cycle, dtype=rhs.dtype)
    try:
        x, info = sla.cg(A, rhs, M=M, rtol=1e-9, atol=1e-12, maxiter=150)
    except TypeError:  # older scipy
        x, info = sla.cg(A, rhs, M=M, tol=1e-9, maxiter=150)
    if info:
        raise ArithmeticError(f"Darcy multigrid CG failed: {info}")
    return x


def _darcy(k, drive, alternate, cavity):
    n = len(k)
    inlet = np.interp((np.arange(n)+.5)/n, (np.arange(32)+.5)/32, drive)
    combine = (lambda a, b: .5*(a+b)) if alternate else _smooth
    ax, ay = combine(k[:, 1:], k[:, :-1]), combine(k[1:], k[:-1])
    if cavity is not None:
        ax[cavity[:, 1:] | cavity[:, :-1]] = 0
        ay[cavity[1:] | cavity[:-1]] = 0
    diag = np.zeros_like(k)
    diag[:, 1:] += ax
    diag[:, :-1] += ax
    diag[1:] += ay
    diag[:-1] += ay
    diag[:, [0, -1]] += 2*k[:, [0, -1]]
    if cavity is not None:
        diag[cavity] = 1.
    dx = -np.pad(ax, ((0, 0), (0, 1))).ravel()[:-1]
    dy = -ay.ravel()
    A = sp.diags([dy, dx, diag.ravel(), dx, dy], [-n, -1, 0, 1, n], format="csr")
    rhs = np.zeros_like(k)
    rhs[:, 0] = 2*k[:, 0]*inlet
    v = _cg(A, rhs.ravel())
    resid = np.linalg.norm(A @ v - rhs.ravel())/max(1.e-12, np.linalg.norm(rhs))
    if resid > 2.e-8:
        raise ArithmeticError(f"Darcy residual {resid}")
    p = v.reshape(n, n)
    u = np.column_stack((2*k[:, 0]*(inlet-p[:, 0]), -ax*np.diff(p, axis=1),
                         2*k[:, -1]*p[:, -1]))*n
    v = np.pad(-ay*np.diff(p, axis=0), ((1, 1), (0, 0)))*n
    flux_gap = abs(u[:, 0].sum()-u[:, -1].sum())/max(1e-12, np.abs(u[:, 0]).sum())
    if flux_gap > 1.e-5:
        raise ArithmeticError(f"Darcy flux imbalance {flux_gap}")
    sy = np.r_[_bins(-u[:, 0], 16), _bins(u[:, -1], 16)][:, None]
    y = np.stack((p, .5*(u[:, 1:]+u[:, :-1]), .5*(v[1:]+v[:-1])), -1)
    return y, sy


def _line_setup(left, center, right, theta):
    """Factor independent tridiagonals, returning arrays ordered [row, col]."""
    a = theta*left
    inv, c = np.empty_like(center), np.zeros_like(center)
    for i in range(len(a)):
        inv[i] = 1./(1.-theta*center[i]-a[i]*c[i-1])
        c[i] = theta*right[i]*inv[i]
    return tuple(np.ascontiguousarray(v) for v in (a, inv, c))


def _march(w, e, s, n, center, ax, bx, cx, ay, by, cy, inlet, steps):
    """Douglas ADI step. Conservative upwind fluxes + centered diffusion."""
    m = len(center)
    out = np.empty((32, m), np.float64)
    u = np.zeros((m, m), np.float64)
    r = np.empty_like(u)
    for step in range(steps):
        t = (step+.5)/steps
        pulse = np.sin(np.pi*min(1., t/.6))**2
        for i in range(m):
            for j in range(m):
                d = center[i, j]*u[i, j]
                if i:
                    d += s[i, j]*u[i-1, j]
                if i+1 < m:
                    d += n[i, j]*u[i+1, j]
                if j+1 < m:
                    d += e[i, j]*u[i, j+1]
                if j:
                    d += w[i, j]*u[i, j-1] + ax[i, j]*r[i, j-1]
                else:
                    d += inlet[i]*pulse
                r[i, j] = d*bx[i, j]
            for j in range(m-2, -1, -1):
                r[i, j] += cx[i, j]*r[i, j+1]
        for i in range(m):
            for j in range(m):
                d = r[i, j]
                if i:
                    d += ay[i, j]*r[i-1, j]
                r[i, j] = d*by[i, j]
        for i in range(m-1, -1, -1):
            for j in range(m):
                if i+1 < m:
                    r[i, j] += cy[i, j]*r[i+1, j]
                u[i, j] += r[i, j]
        if (step+1) % (steps//32) == 0:
            out[(step+1)//(steps//32)-1] = u[:, -1]
    return u, out


def _march_scipy(w, e, s, n, center, ax, bx, cx, ay, by, cy, inlet, steps):
    """The same ADI equations via LAPACK, for hosts without Numba.

    Flatten one orientation at a time. Zero couplings at line boundaries
    turn the independent line solves into a block-diagonal tridiagonal solve.
    The LU factors have already been computed in _line_setup.
    """
    from scipy.linalg.lapack import dgttrs
    m = len(center)
    def factors(a, inv, c):
        iv = inv.flatten()
        diag = 1./iv
        sub = -a.flatten()[1:]*iv[:-1]
        sup = -c.flatten()[:-1]*diag[:-1]
        return sub, diag, sup, np.zeros(m*m-2), np.arange(1, m*m+1, dtype=np.int32)
    def solve_lines(lu, rhs):
        sol, info = dgttrs(*lu, np.ascontiguousarray(rhs).reshape(-1,1), overwrite_b=True)
        if info:
            raise ArithmeticError(f"ADI tridiagonal solve failed: {info}")
        return sol.reshape(m,m)
    xlu, ylu = factors(ax,bx,cx), factors(ay.T,by.T,cy.T)
    out = np.empty((32,m))
    u = np.zeros_like(center)
    for step in range(steps):
        t = (step+.5)/steps
        pulse = np.sin(np.pi*min(1.,t/.6))**2
        rhs = center*u
        rhs[1:] += s[1:]*u[:-1]
        rhs[:-1] += n[:-1]*u[1:]
        rhs[:, :-1] += e[:, :-1]*u[:, 1:]
        rhs[:, 1:] += w[:, 1:]*u[:, :-1]
        rhs[:, 0] += inlet*pulse
        u += solve_lines(ylu, solve_lines(xlu, rhs).T).T
        if (step+1) % (steps//32)==0:
            out[(step+1)//(steps//32)-1] = u[:, -1]
    return u,out


_advance = njit(cache=True, nogil=True)(_march) if njit is not None else _march_scipy


def _transport(psi, pe, drive, alternate, cavity):
    m = len(psi)-1
    u, v = m*np.diff(psi, axis=0), -m*np.diff(psi, axis=1)
    steps = max(32, m)
    left, right = u[:, :-1], u[:, 1:]
    w = np.maximum(left, 0.) + m/pe
    e = np.maximum(-right, 0.) + m/pe
    s = np.maximum(v[:-1], 0.) + m/pe
    n = np.maximum(-v[1:], 0.) + m/pe
    e[:, -1], s[0], n[-1] = 0., 0., 0.
    w[:, 0] += m/pe
    if cavity is not None:
        ew = cavity[:, 1:] != cavity[:, :-1]
        ns = cavity[1:] != cavity[:-1]
        w[:, 1:][ew], e[:, :-1][ew] = 0., 0.
        s[1:][ns], n[:-1][ns] = 0., 0.
    for z in (w, e, s, n):
        z *= m/steps
    profile = np.interp((np.arange(m)+.5)/m, (np.arange(32)+.5)/32, drive)
    source = w[:, 0]*profile
    # Streamfunction gives exact discrete divergence freedom. Keep each
    # directional flux form, including compressibility in the split solves.
    dx = -w-e+(left-right)*(m/steps)
    dy = -s-n+(v[:-1]-v[1:])*(m/steps)
    w[:, 0] = 0.
    theta = 1. if alternate else .5
    horizontal = tuple(np.ascontiguousarray(z.T) for z in _line_setup(w.T, dx.T, e.T, theta))
    vertical = _line_setup(s, dy, n, theta)
    T, out = _advance(w, e, s, n, dx+dy, *horizontal, *vertical, source, steps)
    return T[..., None], np.stack([_bins(t, 32) for t in out], 1)


def solve(task, seed, drive, n=16, layout=2, world=0, topology=False,
          continuous=False, null=False, alternate=False):
    """Return cell-centered [y,x,channel] truth and site-major histories."""
    if n < 16 or n & (n-1) or world not in (0, 1) or task not in ("Darcy", "Transport"):
        raise ValueError("require Darcy/Transport, binary world and dyadic resolution >=16")
    coord = (np.arange(n)+.5)/n
    x, y = np.meshgrid(coord, coord)
    cavity = (np.maximum(abs(x-.5), abs(y-.5)) < .125) if null else None
    rng = np.random.default_rng(int(seed) ^ 0x1DF1A3)
    contrast = 10**rng.uniform(1., 2.)
    if task == "Darcy":
        k, _ = _field(seed, x, y, layout, world if not null else 0, topology, continuous)
        field, sy = _darcy(1.+(contrast-1.)*k, drive, alternate, cavity)
        if null:
            # Neumann cavity with balanced hidden source; use a mean-zero solution.
            theta = 4*np.pi*(x[cavity]-.375)
            field[cavity, 0] = (1-2*world)*np.cos(theta)
            field[cavity, 1] = (1-2*world)*4*np.pi*np.sin(theta)
    else:
        a, b = np.meshgrid(np.arange(n+1)/n, np.arange(n+1)/n)
        _, h = _field(seed, a, b, layout, world if not null else 0, topology, continuous)
        psi = b + .07/layout*np.sin(np.pi*a)*np.sin(np.pi*b)*h
        if null:
            t = np.clip((np.maximum(abs(a-.5), abs(b-.5))-.125)/.2, 0., 1.)
            psi = .5 + (psi-.5)*t*t*(3.-2*t)
        field, sy = _transport(psi, contrast, drive, alternate, cavity)
        if null:
            field[cavity, 0] = 1.-2*world  # isolated initial temperature
    if not (np.isfinite(field).all() and np.isfinite(sy).all()):
        raise ArithmeticError("non-finite FV solution")
    return field.astype("f"), sy.astype("f")


LAYOUT = {"main": 2, "recombine4": 4, "topology4": 4, "long8": 8, "null": 2}
COUNTS = {"train": 8192, "val": 1024, "test": 3328}
TINY = {"train": 16, "val": 4, "test": 26}


def _digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1<<20), b""):
            h.update(b)
    return h.hexdigest()


def _write(path, **fields):
    tmp = path.with_name(path.name+".partial")
    with tmp.open("wb") as f:
        np.savez(f, **fields)
    tmp.replace(path)


def _inputs(task, rng):
    x = np.zeros((32, 8), "f")
    t = (np.arange(32)+.5)/32
    x[:, 1] = t
    x[:, 2] = rng.uniform(.8, 1.2) + sum(
        rng.uniform(-.15, .15)*np.cos(i*np.pi*t) for i in range(1, 5))
    if task == "Darcy":
        sx = np.column_stack((np.repeat([0., 1.], 16), np.tile((np.arange(16)+.5)/16, 2)))
    else:
        sx = np.column_stack((np.ones(32), t))
    return x, sx.astype("f")


def _relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1.e-10))


def _pair(job):
    base, task, part, layer, i, tiny = job
    group = f"{task}-{part}-{layer}-{i:05d}"
    folder = base/part
    receipt = base/"receipts"/(group+".json")
    if receipt.is_file():
        entry = json.loads(receipt.read_text())
        if all((folder/name).exists() and _digest(folder/name)==h for name, h in entry["sha"].items()):
            return entry
    seed = int.from_bytes(hashlib.sha256(("TwinPaths_v1:"+group).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    layout = LAYOUT[layer]
    n0 = 32 if tiny else 32*layout
    x, sx = _inputs(task, rng)
    cont = i%4==3 and layer!="null"
    kwargs = dict(layout=layout, continuous=cont, topology=layer in ("topology4", "long8"),
                  null=layer=="null")
    entry = dict(sha={}, numerical_checks={}, part=part, group=group)
    refine = part=="test" and layer!="null" and i<(1 if tiny else 64)
    n_mesh = (1, 2, 4) if refine else (1,)
    for scale in n_mesh:
        n = n0*scale
        coords = ((np.arange(n, dtype="f")+.5)/n)
        q = np.stack(np.meshgrid(coords, coords), -1).reshape(-1, 2)
        selected = rng.choice(len(q), 64, replace=False) if part!="test" else slice(None)
        label = layer if scale==1 else f"{layer}_mesh{scale}"
        for world in (0, 1):
            y, sy = solve(task, seed, x[:, 2], n, world=world, **kwargs)
            if world==0:
                first_sy = sy
            elif layer=="null" and not np.array_equal(first_sy, sy):
                raise ValueError("null cavity observable")
            name = f"{group}-{world}-{scale}.npz"
            path = folder/name
            _write(path, x=x, q=q[selected], y=y.reshape(n*n, -1)[selected], sx=sx, sy=sy,
                   w=np.ones(len(q[selected]), "f"), group=group, entity=f"{group}-{world}",
                   layer=label, continuous=cont)
            entry["sha"][name] = _digest(path)
            if refine:
                audit = entry["numerical_checks"]
                if scale==1 and i<(1 if tiny else 16):
                    ref, values = solve(task, seed, x[:, 2], n, world=world,
                                        alternate=True, **kwargs)
                    audit[f"{world}_alternate"] = [_relative(y, ref), _relative(sy, values)]
                if scale>1:
                    prev = folder/f"{group}-{world}-{scale//2}.npz"
                    restricted = y.reshape(n//2, 2, n//2, 2, -1).mean((1, 3)).reshape(n*n//4, -1)
                    with np.load(prev, allow_pickle=False) as old:
                        audit[f"{world}_mesh{scale}"] = [_relative(old["y"], restricted),
                                                        _relative(old["sy"], sy)]
    tmp = receipt.with_suffix(".partial")
    tmp.write_text(json.dumps(entry, allow_nan=False))
    tmp.replace(receipt)
    return entry


def _jobs(path, task, tiny):
    for part, n in [("train", 8 if tiny else 4096), ("val", 2 if tiny else 512)]:
        for i in range(n):
            yield path, task, part, "main", i, tiny
    for layer in LAYOUT:
        count = 1 if tiny else 128 if layer=="null" else 256
        for i in range(count):
            yield path, task, "test", layer, i, tiny


def verify(path, tiny=False):
    path = Path(path)
    report = json.loads((path/"provenance.json").read_text())
    if (report["task"]!=path.name or report["tiny"]!=tiny or
            report["compiler_sha256"]!=_digest(__file__)):
        raise ValueError(f"wrong TwinPaths protocol or stale source: {path}")
    counts = {}
    for part, n in (TINY if tiny else COUNTS).items():
        files = sorted((path/part).glob("*.npz"))
        expected = report["samples_sha256"][part]
        if len(files)!=n or len(expected)!=n or any(_digest(p)!=expected.get(p.name) for p in files):
            raise ValueError(f"incomplete TwinPaths data or digest mismatch: {path}/{part}")
        counts[part] = n
    return counts


def _single_thread():
    # Each process owns a PDE solve, not a BLAS pool of its own.
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass


def generate(root, task, tiny, workers):
    dest = Path(root)/task
    if dest.exists():
        return verify(dest, tiny)
    h = _digest(__file__)
    path = dest.with_name(f".twins-{task}-{h[:12]}-tiny{int(tiny)}")
    for part in ("train", "val", "test", "receipts"):
        (path/part).mkdir(parents=True, exist_ok=True)
    jobs = list(_jobs(path, task, tiny))
    sha = {p: {} for p in COUNTS}
    checks = {}
    start = time.monotonic()
    if task=="Transport" and njit is not None:
        solve(task, 1, np.ones(32, "f"))  # precompile before launching workers
    with ProcessPoolExecutor(max_workers=workers, initializer=_single_thread) as pool:
        for j, rec in enumerate(pool.map(_pair, jobs), 1):
            sha[rec["part"]].update(rec["sha"])
            if rec["numerical_checks"]:
                checks[rec["group"]] = rec["numerical_checks"]
            if j%100==0 or j==len(jobs):
                print(f"{task} {j}/{len(jobs)} groups, {time.monotonic()-start:.1f}s", flush=True)
    counts = {p: len(v) for p,v in sha.items()}
    if counts!=(TINY if tiny else COUNTS):
        raise ValueError(counts)
    report = dict(task=task, tiny=tiny, counts=counts, compiler_sha256=h, samples_sha256=sha,
                  adi="numba" if njit is not None else "scipy",
                  numerical_audit_relative_l2_field_sensor=checks)
    (path/"provenance.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    path.rename(dest)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--tasks", nargs="+", choices=("Darcy", "Transport"), default=["Darcy","Transport"])
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    for task in args.tasks:
        count = (verify(args.root/task, args.tiny) if args.verify_only else
                 generate(args.root, task, args.tiny, args.workers))
        print(task, count, flush=True)


if __name__ == "__main__":
    main()
