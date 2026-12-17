"""Controlled, synthetic PDE operators with a permanent central observation gap.

Coated solves -div(k grad u) + gamma*u = 0 on the unit square. Pulse solves
u_tt + gamma*u_t = div(k grad u), initially at rest, to T=0.85. Both have
two prescribed, separately sampled Dirichlet signals and zero Dirichlet
conditions at the bottom and top. A rotated coated ellipse changes the
medium on each object. All physical parameters are recoverable from x.

One fixed slot layout is shared by grid operators and point operators:

* x[0:32] and x[32:64] encode the two Dirichlet signals. Columns 0:2
  are (side, normalized height) for Coated or (side, normalized time)
  for Pulse. Pulse's spatial profile is fixed to sin(pi*y). Column 2 is
  the signed side (-1 or 1), column 3 the signed signal.
* x[64:96] and x[96:128] encode the uniformly parameterized outer and
  inner ellipse contours in columns 0:2. Column 4 identifies the contour
  (1 or 2), column 5 is the coefficient immediately inside that contour.
  The uncoated background has k=1. Angles are measured counterclockwise.
* Column 6 is the reaction or damping coefficient and column 7 is the
  observation time (0 for Coated). Unused values are zero.
* q is an array of spatial cell centers, y the scalar value at q, and w
  equal normalized cell weights. No output, output statistic or inferred
  flux enters x. sx and sy are empty. A target object has no probes.

Training records expose only 192 sparse exterior values. Validation and
holdout records contain central values for the scorer alone. No holdout
labels are created on import, by the audit CLI, or by input-only calls.
"""
import os
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

from dataclasses import dataclass
import hashlib
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


TASKS = ("Coated", "Pulse")
SPLITS = ("train", "val", "test")
REGIMES = ("id", "geometry", "frequency", "joint")
SEED = 20261218
GRID = 48
STEPS = 128
TIME = .85
LENGTHS = dict(train=192, val=256, test=484)
CHANNELS = dict.fromkeys(TASKS, 1)


def _natural(i):
    if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or not 0 <= i < 2**32:
        raise ValueError("expected a nonnegative 32-bit integer")
    return int(i)


def regime(split, index):
    """Holdout schedule in generation order. No random stream or label needed."""
    if split not in SPLITS:
        raise ValueError("unknown split")
    return REGIMES[_natural(index) % 4] if split == "test" else "id"


def _rng(task, split, seed, index, stream):
    if task not in TASKS or split not in SPLITS:
        raise ValueError("unknown task or split")
    key = [0xC0A7, _natural(seed), TASKS.index(task), SPLITS.index(split), _natural(index), stream]
    return np.random.default_rng(key)


def _contours(task, rng, shifted):
    center = rng.uniform(.405, .595, 2)
    angle = rng.uniform(-np.pi/6., np.pi/6.) + shifted*np.pi/2.
    axes = rng.uniform([.24, .105], [.33, .165])
    shell = rng.uniform(.5, .75)
    if task == "Coated":
        coeff = np.exp(rng.uniform(np.log(.4), np.log(2.5), 2))
    else:
        coeff = np.exp(rng.uniform(np.log(.55), np.log(1.75), 2))
    basis = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    theta = 2.*np.pi*np.arange(32)/32.
    delta = (np.column_stack((np.cos(theta), np.sin(theta)))*axes) @ basis
    return (center+delta, center+shell*delta), coeff


def _signals(task, rng, shifted):
    t = np.linspace(0., 1., 32)
    # An independently sampled pair with a low-frequency component in
    # every regime. Only the additional harmonics change out of support.
    harmonics = np.array([1., 5., 6., 7.]) if shifted else np.arange(1., 5.)
    amp = rng.uniform(.5, 1.5, (2, 1))
    coef = rng.uniform(-1., 1., (2, len(harmonics)))
    coef[:, 0] = rng.choice([-1., 1.], 2)
    signal = (coef * [1., .8, .6, .4]) @ np.sin(np.pi*harmonics[:, None]*t)
    if task == "Pulse":
        signal *= np.sin(np.pi*t)**2
    signal[:, [0, -1]] = 0.
    return t, amp*signal


def external(task, split, seed, index):
    """Generate one x without evaluating a response or reading any data."""
    condition = regime(split, index)
    contours, coeff = _contours(task, _rng(task, split, seed, index, 0),
                                condition in ("geometry", "joint"))
    t, drive = _signals(task, _rng(task, split, seed, index, 1),
                        condition in ("frequency", "joint"))
    params = _rng(task, split, seed, index, 2)
    x = np.zeros((128, 8), np.float32)
    for j in (0, 1):
        side = x[32*j:32*(j+1)]
        side[:, :4] = np.column_stack((np.full(32, j), t, np.full(32, 2*j-1), drive[j]))
        contour = x[64+32*j:96+32*j]
        contour[:, :2] = contours[j]
        contour[:, 4:6] = (j+1, coeff[j])
    x[:, 6] = params.uniform(.5, 6.) if task == "Coated" else params.uniform(.3, 1.2)
    x[:, 7] = 0. if task == "Coated" else TIME
    return x


def _geometry(points):
    """Recover ellipse center and principal vectors solely from released tokens."""
    center = points.mean(0)
    if points.shape != (32, 2):
        raise ValueError("32 contour coordinates required")
    theta = 2.*np.pi*np.arange(32)/32.
    basis = np.stack((np.cos(theta), np.sin(theta))) @ (points-center)/16.
    if abs(np.linalg.det(basis)) < 1.e-8:
        raise ValueError("degenerate ellipse")
    return center, basis


def medium(x, n=GRID):
    """Cell-centered coefficient for a grid operator, independent of labels."""
    x = np.asarray(x, dtype=float)
    if x.shape != (128, 8) or not np.isfinite(x).all():
        raise ValueError("invalid external token array")
    u = (np.arange(n)+.5)/n
    xy = np.stack(np.meshgrid(u, u), axis=-1)
    k = np.ones((n, n))
    for start in (64, 96):
        center, basis = _geometry(x[start:start+32, :2])
        normalized = (xy-center) @ np.linalg.inv(basis)
        k[np.square(normalized).sum(2) < 1.] = x[start, 5]
    if k.min() <= 0:
        raise ValueError("hidden or invalid material coefficient")
    return k


def _sample(task, split, seed, index):
    """Geometry-only cell indices, ordered as row then column."""
    if split == "train":
        # One independently jittered center per 3-by-3 exterior cell block.
        tiles = np.indices((16, 16)).reshape(2, -1).T
        tiles = tiles[~((tiles >= 4) & (tiles < 12)).all(1)]
        rng = _rng(task, split, seed, index, 3)
        return 3*tiles+rng.integers(0, 3, size=tiles.shape)
    side = 16 if split == "val" else 22
    return np.indices((side, side)).reshape(2, -1).T + (GRID-side)//2


def inputs(task, split, seed, index):
    """Input-only metadata. The group is for bookkeeping, never a covariate."""
    x = external(task, split, seed, index)
    ij = _sample(task, split, seed, index)
    q = np.asarray((ij[:, ::-1]+.5)/GRID, dtype=np.float32)
    name = f"{task}-{split}-{seed}-{index:08d}-{regime(split, index)}"
    return dict(x=x, q=q, w=np.full(len(q), 1./len(q), dtype=np.float32),
                sx=np.empty((0, 2), np.float32), sy=np.empty((0, 1), np.float32),
                group=name)


def _harmonic(x, y):
    return 2.*x*y/(x+y)


@dataclass
class Operator:
    k: np.ndarray
    matrix: sparse.csr_matrix
    bound: float


def _assemble(k):
    """Conservative cell-centered negative diffusion and boundary lift.

    Interior faces use harmonic permeability. Dirichlet faces are half a
    cell width from the adjacent cell center, including both corner faces.
    """
    n = len(k)
    east = _harmonic(k[:, 1:], k[:, :-1])
    north = _harmonic(k[1:], k[:-1])
    diag = np.zeros_like(k)
    diag[:, 1:] += east
    diag[:, :-1] += east
    diag[1:] += north
    diag[:-1] += north
    extra = np.zeros_like(k)
    extra[:, [0, -1]] += 2.*k[:, [0, -1]]
    extra[[0, -1], :] += 2.*k[[0, -1], :]
    bound = float(np.max(2.*diag+extra)*n*n)
    dx = -np.pad(east, ((0, 0), (0, 1))).ravel()[:-1]
    dy = -north.ravel()
    matrix = sparse.diags((dy, dx, (diag+extra).ravel(), dx, dy), (-n, -1, 0, 1, n),
                          shape=(n*n, n*n), format="csr")
    return Operator(k, matrix*(n*n), bound)


def _boundary(x, n, steps):
    u = (np.arange(n)+.5)/n
    if steps == 0:
        return np.stack([np.interp(u, row[:, 1], row[:, 3]) for row in (x[:32], x[32:64])])[None]
    t = np.arange(steps+1)/steps
    signals = np.column_stack([np.interp(t, row[:, 1], row[:, 3])
                               for row in (x[:32], x[32:64])])
    return signals[:, :, None]*np.sin(np.pi*u)


def _lift(k, boundary):
    n = len(k)
    f = np.zeros_like(k)
    f[:, [0, -1]] = 2.*n*n*k[:, [0, -1]]*boundary.T
    return f.ravel()


def _divergence(k, u, boundary):
    """Independent check using explicit face fluxes, not the sparse matrix."""
    n = len(k)
    fx = np.empty((n, n+1))
    fy = np.empty((n+1, n))
    fx[:, 1:-1] = 2.*np.diff(u, axis=1)/(1./k[:, :-1]+1./k[:, 1:])
    fy[1:-1] = 2.*np.diff(u, axis=0)/(1./k[:-1]+1./k[1:])
    fx[:, 0] = 2.*k[:, 0]*(u[:, 0]-boundary[0])
    fx[:, -1] = 2.*k[:, -1]*(boundary[1]-u[:, -1])
    fy[0] = 2.*k[0]*u[0]
    fy[-1] = -2.*k[-1]*u[-1]
    return n*n*(np.diff(fx, axis=1)+np.diff(fy, axis=0))


def _boundary_error(k, u, boundary):
    """Recover the specified face values via the algebraic ghost-cell rule."""
    left, right = boundary
    top = np.zeros(len(k))
    walls = np.stack((left, right, top, top))
    cells = np.stack((u[:, 0], u[:, -1], u[0], u[-1]))
    ghost = 2.*walls-cells
    return float(np.max(np.abs(.5*(ghost+cells)-walls)))


def _error(delta, *terms):
    norm = sum(np.linalg.norm(t) for t in terms)
    return float(np.linalg.norm(delta)/max(1.e-12, norm))


def _coated(op, gamma, boundary, audit):
    n = len(op.k)
    matrix = op.matrix+gamma*sparse.eye(n*n, format="csr")
    rhs = _lift(op.k, boundary)
    u = spsolve(matrix, rhs).reshape(n, n)
    diag = {}
    if audit:
        div = _divergence(op.k, u, boundary)
        diag.update(residual=_error(gamma*u-div, rhs, gamma*u),
                    boundary=_boundary_error(op.k, u, boundary),
                    maximum_principle=float(max(0., abs(u).max()-abs(boundary).max())))
    return u, diag


def _pulse(op, gamma, boundary, T, audit, initial=None):
    """Centered second-order updates with implicit centered damping.

    A known upper bound on dt² times the largest eigenvalue of the
    negative diffusion operator is checked before any time step.
    """
    n = len(op.k)
    steps = len(boundary)-1
    dt = T/steps
    cfl2 = dt*dt*op.bound
    if cfl2 >= 4. or gamma < 0. or dt <= 0:
        raise ValueError("unsafe wave step or damping")
    prev = np.zeros(n*n) if initial is None else np.asarray(initial, dtype=float).reshape(n*n)
    u = prev+.5*dt**2*(_lift(op.k, boundary[0])-op.matrix@prev)
    c = .5*gamma*dt
    worst, face = 0., 0.
    work = dissipation = 0.
    if audit:
        energy0 = .5*(np.sum(((u-prev)/dt)**2)+u@(op.matrix@prev))
    for j in range(1, steps):
        applied = _lift(op.k, boundary[j])
        rhs = applied-op.matrix@u
        nxt = (2.*u - (1.-c)*prev+dt*dt*rhs)/(1.+c)
        if audit:
            val = u.reshape(n, n)
            div = _divergence(op.k, val, boundary[j]).ravel()
            inertia = (nxt-2.*u+prev)/(dt*dt)
            drag = gamma*(nxt-prev)/(2.*dt)
            worst = max(worst, _error(inertia+drag-div, div, inertia, drag))
            face = max(face, _boundary_error(op.k, val, boundary[j]))
            center_v = (nxt-prev)/(2.*dt)
            work += dt*(center_v@applied)
            dissipation += gamma*dt*(center_v@center_v)
        prev, u = u, nxt
    diag = {}
    if audit:
        # Exact discrete work/energy identity for the staggered kinetic
        # energy and bilinear potential of this time-centered update.
        energy1 = .5*(np.sum(((u-prev)/dt)**2)+u@(op.matrix@prev))
        imbalance = abs(energy1-energy0-work+dissipation)
        norm = max(1.e-12, abs(energy1)+abs(energy0)+abs(work)+dissipation)
        diag = dict(cfl_squared_bound=cfl2, residual=worst, boundary=face,
                    energy_balance=float(imbalance/norm))
    return u.reshape(n, n), diag


def solve(task, x, *, n=GRID, steps=STEPS, audit=False):
    """Solve a case from its released physical inputs alone, in float64."""
    if task not in TASKS or n < 4 or steps < 2:
        raise ValueError("invalid task or mesh")
    x = np.asarray(x, dtype=float)
    op = _assemble(medium(x, n))
    gamma = x[0, 6]
    if task == "Coated":
        u, diag = _coated(op, gamma, _boundary(x, n, 0)[0], audit)
    else:
        u, diag = _pulse(op, gamma, _boundary(x, n, steps), x[0, 7], audit)
    if not np.isfinite(u).all():
        raise FloatingPointError("nonfinite PDE field")
    return u, diag


def _record(task, split, seed, index, audit=False):
    row = inputs(task, split, seed, index)
    u, diag = solve(task, row["x"], audit=audit)
    i, j = np.floor(GRID*row["q"]).astype(int).T
    row["y"] = np.asarray(u[j, i, None], dtype=np.float32)
    return row, diag


def generate(task, split, seed, count):
    """Lazy Atlas-style records. Order and each sample are prefix stable."""
    if task not in TASKS or split not in SPLITS:
        raise ValueError("unknown task or split")
    _natural(seed)
    for index in range(_natural(count)):
        yield _record(task, split, seed, index)[0]


def ambiguity_pair(task, seed=SEED, index=0):
    """Separate val-only intervention with a deliberately unobserved core k.

    Both records have exactly the same released covariates, coordinates
    and group. The masked coefficient is encoded by the sentinel zero.
    This counterexample does not apply to the fully specified main task.
    """
    row = inputs(task, "val", seed, index)
    i, j = np.floor(GRID*row["q"]).astype(int).T
    out = []
    for coeff in ((.4, 2.5) if task == "Coated" else (.55, 1.75)):
        x = row["x"].copy()
        x[96:, 5] = coeff
        u, _ = solve(task, x)
        x[96:, 5] = 0.
        out.append(dict(row, x=x, y=np.asarray(u[j, i, None], dtype=np.float32)))
    return tuple(out)


def model_inputs(x, q, layout="tokens", n=GRID):
    """Common input-only adapter. No solver output or train statistic is needed.

    tokens: external [128,8] and query positions [M,2].
    branch: same fixed-order external vector [1024] and positions [M,2].
    grid: [n,n,8] at cell centers for raster operators, in (row, col, feature)
    order. Features are horizontal and vertical coordinates, k, gamma, T,
    left signal, right signal, and normalized signal argument. In the last
    three channels the first 32 rows store the 32 samples, with zero padding
    afterwards. In Pulse the signal argument is normalized time.
    This deterministic adapter
    can be passed to any baseline; it never evaluates a PDE.
    """
    x = np.asarray(x, dtype=np.float32)
    q = np.asarray(q, dtype=np.float32)
    if (x.shape != (128, 8) or q.ndim != 2 or q.shape[1] != 2 or
            not np.isfinite(x).all() or not np.isfinite(q).all()):
        raise ValueError("expected finite external tokens and 2D coordinates")
    if layout == "tokens":
        return x, q
    if layout == "branch":
        return x.ravel(), q
    if layout != "grid" or n < 32:
        raise ValueError("use tokens, branch or grid at resolution >=32")
    t = (np.arange(n)+.5)/n
    grid = np.empty((n, n, 8), np.float32)
    grid[:, :, 0] = t
    grid[:, :, 1] = t[:, None]
    grid[:, :, 2] = medium(x, n)
    grid[:, :, 3:5] = x[0, 6:]
    abscissa = np.r_[x[:32, 1], np.zeros(n-32)]
    for j in (0, 1):
        rows = x[32*j:32*(j+1)]
        grid[:, :, 5+j] = np.pad(rows[:, 3], (0, n-32))[:, None]
    grid[:, :, 7] = abscissa[:, None]
    return grid, q


def _manufactured(n):
    """Analytic checks on a uniform medium, independent of generated samples."""
    h = (np.arange(n)+.5)/n
    phi = np.sin(np.pi*h)
    op = _assemble(np.ones((n, n)))
    gamma = 1.5
    mu = np.sqrt(np.pi**2+gamma)
    exact = phi[:, None]*(np.sinh(mu*(1.-h))/np.sinh(mu))
    u, _ = _coated(op, gamma, np.stack((phi, np.zeros(n))), False)
    steady = np.sqrt(np.mean((u-exact)**2))
    # A single homogeneous eigenmode, zero start velocity and zero wall pulses.
    steps = int(n*3)
    gamma = .75
    omega = np.sqrt(2.*np.pi**2-.25*gamma**2)
    initial = np.outer(phi, phi)
    factor = np.exp(-.5*gamma*TIME)*(np.cos(omega*TIME)+.5*gamma*np.sin(omega*TIME)/omega)
    wave, _ = _pulse(op, gamma, np.zeros((steps+1, 2, n)), TIME, False, initial)
    return dict(n=n, Coated=float(steady), Pulse=float(np.sqrt(np.mean((wave-factor*initial)**2))))


def _fingerprint(*values):
    h = hashlib.sha256()
    for v in values:
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def _check_row(task, split, row):
    m = LENGTHS[split]
    schema = dict(x=(128, 8), q=(m, 2), y=(m, 1), w=(m,), sx=(0, 2), sy=(0, 1))
    if set(row) != set(schema) | {"group"} or not isinstance(row["group"], str):
        raise ValueError("record fields")
    for key, shape in schema.items():
        a = row[key]
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"{task}/{split} invalid array {key}")
    q = row["q"]
    inside = np.max(np.abs(q-.5), axis=1) < .25
    if ((split == "train" and inside.any()) or (split != "train" and not inside.all()) or
            len(np.unique(q, axis=0)) != len(q) or not np.isclose(row["w"].sum(), 1.) or
            row["w"].min() <= 0 or not np.all((q > 0.) & (q < 1.)) or
            not np.all((row["x"][:, :2] >= 0.) & (row["x"][:, :2] <= 1.))):
        raise ValueError(f"{task}/{split} invalid locations or weights")


def _refinement(task, x):
    # The discrete fields are not exact continuum labels. Measure error from
    # doubling the actual grid and step counts, using cell-average restriction.
    fine, _ = solve(task, x, n=GRID*2, steps=STEPS*2)
    coarse, _ = solve(task, x)
    restrict = fine.reshape(GRID, 2, GRID, 2).mean((1, 3))
    err = coarse-restrict
    region = slice(GRID//4, 3*GRID//4)
    return dict(full_rmse=float(np.sqrt(np.mean(err*err))),
                relative_l2=float(np.linalg.norm(err)/max(np.linalg.norm(restrict), 1.e-12)),
                center_rmse=float(np.sqrt(np.mean(err[region, region]**2))))


def audit(seed=SEED, train=16, val=8):
    """Small train / val-only audit. No holdout inference or label generation."""
    import time
    from pathlib import Path
    import scipy
    if min(_natural(train), _natural(val)) == 0:
        raise ValueError("two nonempty development splits required")
    analytic = [_manufactured(n) for n in (24, 48, 96)]
    for task in TASKS:
        if any(a[task]/b[task] < 3.5 for a, b in zip(analytic, analytic[1:])):
            raise ArithmeticError("manufactured solution convergence")
    summary = dict(
        seed=seed, numpy=np.__version__, scipy=scipy.__version__, resolutions=analytic,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        split_scope=["train", "val"], formal_holdout_solved=False,
        synthetic=True, grid=GRID, wave_steps=STEPS, tasks={})
    all_groups, all_inputs = set(), set()
    records = []
    for task in TASKS:
        views, cases = {}, {}
        for split, count in (("train", train), ("val", val)):
            geometry, signal, coords = set(), set(), set()
            detail = []
            values = []
            for j in range(count):
                row, diag = _record(task, split, seed, j, audit=True)
                _check_row(task, split, row)
                x, q, y = row["x"], row["q"], row["y"]
                name, token = row["group"], _fingerprint(x)
                if name in all_groups or token in all_inputs:
                    raise ValueError("repeated object or external input")
                all_groups.add(name)
                all_inputs.add(token)
                geom, drive = _fingerprint(x[64:, :2]), _fingerprint(x[:64, 3])
                geometry.add(geom)
                signal.add(drive)
                coords.update(map(tuple, q))
                values.append(y.ravel())
                diag["group"] = name
                if (diag["residual"] > 1.e-10 or diag["boundary"] > 1.e-12 or
                        diag.get("maximum_principle", 0.) > 1.e-10 or
                        diag.get("energy_balance", 0.) > 1.e-10 or
                        diag.get("cfl_squared_bound", 0.) >= 4.):
                    raise ArithmeticError(f"PDE checks failed: {name}")
                detail.append(diag)
                records.append(dict(task=task, split=split, group=name, x_sha256=token,
                                    geometry_sha256=geom, signal_sha256=drive,
                                    field_sha256=_fingerprint(q, y), **{
                                        k: v for k, v in diag.items() if k != "group"}))
            if len(geometry) != count or len(signal) != count:
                raise ValueError("duplicate contour or signal")
            # Separate timed run without the expensive explicit residual checks.
            start = time.perf_counter()
            for j, timed in enumerate(generate(task, split, seed, count)):
                if not np.array_equal(timed["y"].ravel(), values[j]):
                    raise ArithmeticError("non-reproducible label")
            seconds = time.perf_counter()-start
            cases[split] = (geometry, signal, coords)
            views[split] = dict(
                count=count, queries=LENGTHS[split], unique_locations=len(coords),
                field_sd=float(np.std(np.concatenate(values), dtype=float)),
                generation_seconds=seconds, seconds_per_record=seconds/count,
                maxima={key: max(d[key] for d in detail) for key in detail[0] if key != "group"},
                first_case_refinement=_refinement(task, external(task, split, seed, 0)))
        overlaps = {key: len(tr & va) for key, tr, va in zip(
            ("geometry", "drive", "coordinates"), cases["train"], cases["val"])}
        if any(overlaps.values()):
            raise AssertionError("overlap in geometric, drive or coordinate support")
        a, b = ambiguity_pair(task, seed)
        if not all(np.array_equal(a[k], b[k]) for k in a if k != "y"):
            raise AssertionError("counterexample covariates differ")
        gap = float(np.sqrt(np.mean(np.square(a["y"].astype(float)-b["y"]))))
        if gap <= 0.:
            raise ArithmeticError("unresolved hidden material")
        summary["tasks"][task] = dict(
            views=views, overlap=overlaps,
            counterexample=dict(split="val", index=0, hidden="core k only",
                                rms_separation=gap, worst_case_rmse_lower_bound=.5*gap))
    summary["distinct_groups"] = len(all_groups)
    summary["distinct_inputs"] = len(all_inputs)
    return summary, records


def main():
    import argparse
    import csv
    import json
    from pathlib import Path
    p = argparse.ArgumentParser(description="Synthetic development-only PDE audit")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--train", type=int, default=16)
    p.add_argument("--val", type=int, default=8)
    args = p.parse_args()
    summary, rows = audit(args.seed, args.train, args.val)
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out/"audit.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    with (args.out/"cases.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} synthetic train/val samples verified. {args.out}")


if __name__ == "__main__":
    main()
