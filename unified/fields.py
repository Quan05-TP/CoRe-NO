"""Three source mechanisms and one combined boundary-response problem on (0,1)^2.

The first temperature or concentration u is the observed field. The common
equation, with known spatial data and zero top and bottom values, is

  -div(k grad u) + b.grad u + a u + r u |u|^3 + h (u-v) = s.
  -div(l grad v) + c v + h (v-u) = t             if h is present.

Drift uses a constant divergence-free drift b with reaction. Radiant uses a
positive heterogeneous conductor and a fourth-power sink (positive data,
zero reference temperature). Exchange couples two diffusive continua with
complementary permeability. Combined holds out the simultaneous action of
drift and radiation. Inactive terms vanish. These are independent
random media in a shared family, not real data or community benchmarks.

The 256 external tokens are a known 16 x 16 coefficient raster in increasing
(x,y) order. Column meanings in every system:

    0:2 position, 2:4 conductivities k,l, 4:6 velocity, 6:10 a,r,h,c,
    10:12 Dirichlet u,v on x=0,1 (zero elsewhere), 12:14 sources s,t.

Bilinear interpolation defines the coefficients on all solver grids. No
hidden geometry or unreleased forcing is used. Sources and material maps
are known inputs, not measurements of either state. All four outer walls
have prescribed values. The inactive second continuum has zero state.

f is a local physics dictionary evaluated at query coordinates:

    0:2 coarse u,v, 2:6 ux,uy,vx,vy, 6:14 k,l,bx,by,a,r,h,c,
    14:16 s,t, 16:19 b.grad u, r u |u|^3, h(u-v), 19 wall distance,
    20:22 bilinear left-right lifts for u,v.

Training reveals 80 random exterior values per object. Both scoring splits
query every point in a common 12 x 12 withheld square and reveal no state
to the estimator. Use inputs() for prediction. Only generate() computes
fine labels. An 18 x 18 equation-aware control is available via coarse().
"""
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


TASKS = ("Drift", "Radiant", "Exchange")
UNSEEN = "Combined"
ALL = (*TASKS, UNSEEN)
SPLITS = ("train", "val", "test")
REGIMES = ("id", "geometry", "frequency", "joint")
GRID = 36
COARSE = 8
RASTER = 16
X_DIM = 14
F_DIM = 22


def _integer(i):
    if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or not 0 <= i < 2**32:
        raise ValueError("expected nonnegative 32-bit integer")
    return int(i)


def regime(split, index):
    if split not in SPLITS:
        raise ValueError("unknown split")
    i = _integer(index)
    return REGIMES[0 if split == "train" else i % 4]


def _rng(task, split, seed, i, stream):
    return np.random.default_rng([2742107, seed, ALL.index(task), SPLITS.index(split), i, stream])


def _grid(n):
    d = np.linspace(0., 1., n)
    return np.stack(np.meshgrid(d, d, indexing="ij"), axis=-1)


def _tokens(task, split, seed, index):
    """Generate external fields only. A shifted medium has two extra interfaces."""
    style = regime(split, index)
    shifted = style in ("geometry", "joint")
    high = style in ("frequency", "joint")
    rng = _rng(task, split, seed, index, 0)
    positions = _grid(RASTER)
    x, y = positions.transpose(2, 0, 1)
    theta = rng.uniform(0., np.pi)
    a = np.cos(theta)*(x-.5)+np.sin(theta)*(y-.5)
    b = -np.sin(theta)*(x-.5)+np.cos(theta)*(y-.5)
    phase = rng.uniform(-np.pi, np.pi)
    bend = b + .105*np.sin(2.*np.pi*a+phase) + rng.uniform(-.12, .12)
    width = rng.uniform(.08, .18)
    if shifted:
        bend = np.abs(bend)-rng.uniform(.17, .26)
        width *= .66
    solid = .5+.5*np.tanh((width-np.abs(bend))/.035)
    contrast = np.exp(rng.uniform(np.log(3.), np.log(12.)))
    medium = rng.uniform(.55, 1.3) * np.exp((.5-solid)*np.log(contrast))
    z = np.zeros((RASTER, RASTER, X_DIM))
    z[..., :2] = positions
    z[..., 2] = medium
    z[..., 3] = 1.
    z[..., 6] = rng.uniform(.2, 2.)*(1.+solid)
    # Resolved spatial forcing. It can be read back from the input raster.
    px, py = rng.uniform(.15, .85, 2)
    source = np.exp(-((x-px)**2+(y-py)**2)/.06)
    z[..., 12] = rng.uniform(1., 5.)*source
    if task in ("Drift", UNSEEN):
        angle = rng.uniform(0., 2.*np.pi)
        z[..., 4:6] = rng.uniform(3., 16.)*np.array([np.cos(angle), np.sin(angle)])
    if task in ("Radiant", UNSEEN):
        z[..., 7] = rng.uniform(3., 16.)*(1.+solid)
    elif task == "Exchange":
        z[..., 3] = rng.uniform(.45, .95)/medium
        z[..., 8] = rng.uniform(5., 40.)*(.25+solid)
        z[..., 9] = rng.uniform(.2, 2.)
        z[..., 13] = rng.uniform(1., 5.)*source[::-1, ::-1]
    # Keep identical random-stream ordering for the two frequency regimes.
    signal_rng = _rng(task, split, seed, index, 1)
    v = y[0]
    modes = np.arange(1, 4)+(3 if high else 0)
    for side in (0, -1):
        for c in range(2 if task == "Exchange" else 1):
            coeff = signal_rng.normal(size=3)
            wave = np.sin(np.pi*v[:, None]*modes) @ (coeff/np.linalg.norm(coeff))
            if task in ("Radiant", UNSEEN):
                wave = np.sin(np.pi*v)*(1.+.5*wave)
            else:
                wave += signal_rng.uniform(-.5, .5)*np.sin(np.pi*v)
            z[side, :, 10+c] = signal_rng.uniform(.45, 1.4)*wave
    z[:, [0, -1], 10:12] = 0.
    return z.reshape(-1, X_DIM).astype("f4")


def _sample(field, positions):
    """Bilinear sampling of a square nodal grid, including both endpoints."""
    n = len(field)-1
    uv = np.clip(positions, 0., 1.)*n
    index = np.minimum(uv.astype(np.intp), n-1)
    i, j = index[..., 0], index[..., 1]
    a, b = (uv-index)[..., :1], (uv-index)[..., 1:]
    return ((1.-a)*((1.-b)*field[i, j]+b*field[i, j+1])
            + a*((1.-b)*field[i+1, j]+b*field[i+1, j+1]))


@lru_cache(maxsize=16)
def _stencil(n):
    coord = _grid(n+2)
    ids = np.full((n+2, n+2), -1, np.int32)
    ids[1:-1, 1:-1] = np.arange(n*n).reshape(n, n)
    # Four neighbors of each interior grid point, x then y directions.
    center = np.arange((n+2)**2).reshape(n+2, n+2)[1:-1, 1:-1].ravel()
    neighbors = center[:, None]+np.array([-n-2, n+2, -1, 1])
    places = ids.ravel()[neighbors]
    inside = places >= 0
    row = np.broadcast_to(np.arange(n*n)[:, None], places.shape)[inside]
    return coord, center, neighbors, inside, row, places[inside]

def _system(n, z, layer):
    """Conservative harmonic face conductances on a uniform nodal grid.

    Exponentially fitted two-point fluxes stabilize the advective regime.
    The drift is spatially constant, so the diagonal can be assembled from
    outgoing neighbor weights while retaining exact constant preservation.
    """
    _, center, neighbors, inside, row, col = _stencil(n)
    h = 1./(n+1)
    k = z[:, 2+layer]
    face = 2.*k[center, None]*k[neighbors]/(k[center, None]+k[neighbors])
    weights = face/h**2
    if not layer and z[0, 4:6].any():
        vx, vy = z[0, 4:6]
        peclet = h*np.array([-vx, vx, -vy, vy])/face
        weights *= np.divide(peclet, np.expm1(peclet),
                             out=np.ones_like(peclet), where=peclet != 0.)
    diag = weights.sum(1)+z[center, 9 if layer else 6]+z[center, 8]
    rhs = z[center, 12+layer]+np.sum(weights*(~inside)*z[neighbors, 10+layer], axis=1)
    a = sparse.csc_matrix((-weights[inside], (row, col)), shape=(n*n, n*n))
    a.setdiag(diag)
    return a, rhs


def _solve(tokens, n):
    grid, center, *_ = _stencil(n)
    raster = tokens.astype(float).reshape(RASTER, RASTER, X_DIM)
    z = _sample(raster, grid).reshape(-1, X_DIM)
    out = np.zeros((n+2, n+2, 2))
    out[[0, -1]] = z.reshape(n+2, n+2, X_DIM)[[0, -1], :, 10:12]
    a, rhs = _system(n, z, 0)
    h = z[center, 8]
    radiative = z[center, 7]
    if h.any():
        second, source = _system(n, z, 1)
        cross = sparse.diags(-h)
        coupled = sparse.bmat([[a, cross], [cross, second]], format="csc")
        u, v = np.split(spsolve(coupled, np.r_[rhs, source]), 2)
        out[1:-1, 1:-1, 1] = v.reshape(n, n)
    else:
        u = spsolve(a, rhs)
        if radiative.any():
            # For the nonnegative data the linear solution is a supersolution.
            # Newton iterations descend to the unique monotone sink solution.
            tol = 1.e-10*(1.+np.linalg.norm(rhs, np.inf))
            for _ in range(16):
                rate = radiative*np.abs(u)**3
                residual = a@u+rate*u-rhs
                if np.linalg.norm(residual, np.inf) <= tol:
                    break
                jac = a+sparse.diags(4.*rate, format="csc")
                u -= spsolve(jac, residual)
            else:
                raise ArithmeticError("radiative balance failed to converge")
    out[1:-1, 1:-1, 0] = u.reshape(n, n)
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite PDE solution")
    return out


def _features(tokens, q):
    coarse_grid = _solve(tokens, COARSE)
    dx, dy = np.gradient(coarse_grid, 1./(COARSE+1), axis=(0, 1), edge_order=2)
    u, v, ux, uy, vx, vy = _sample(np.concatenate((coarse_grid, dx, dy), 2), q).T
    raster = tokens.reshape(RASTER, RASTER, X_DIM).astype(float)
    data = _sample(raster, q)
    drift = data[:, 4]*ux+data[:, 5]*uy
    sink = data[:, 7]*u*abs(u)**3
    exchange = data[:, 8]*(u-v)
    wall = np.minimum(q, 1.-q).min(1)
    left, right = q.copy(), q.copy()
    left[:, 0] = 0.
    right[:, 0] = 1.
    lift = ((1.-q[:, :1])*_sample(raster, left)[:, 10:12]
            + q[:, :1]*_sample(raster, right)[:, 10:12])
    return np.column_stack((u, v, ux, uy, vx, vy, data[:, 2:10], data[:, 12:14],
                            drift, sink, exchange, wall, lift)).astype("f4")


def _observations(task, split, seed, count):
    if task not in ALL or split not in SPLITS:
        raise ValueError("invalid task or split")
    seed, count = _integer(seed), _integer(count)
    if not count:
        raise ValueError("nonempty batch expected")
    grid = _stencil(GRID)[0][1:-1, 1:-1].reshape(-1, 2)
    center = np.max(abs(grid-.5), axis=1) < 1./6.
    train = split == "train"
    ids = np.flatnonzero(~center if train else center)
    selected = []
    for i in range(count):
        take = _rng(task, split, seed, i, 2).choice(ids, 80, replace=False) if train else ids
        selected.append(take)
    selected = np.stack(selected)
    x = np.stack([_tokens(task, split, seed, i) for i in range(count)])
    q = grid[selected].astype("f4")
    groups = np.array([f"{task}-{split}-{seed}-{i}" for i in range(count)])
    return dict(x=x, q=q, w=np.full(q.shape[:2], 1./len(q[0]), "f4"), group=groups), selected


def inputs(task, split, seed, count):
    """Prediction-only panel. Computes 8 x 8 coarse features, never fine labels."""
    batch, _ = _observations(task, split, seed, count)
    batch["f"] = np.stack([_features(t, q) for t, q in zip(batch["x"], batch["q"])])
    return batch


def coarse(task, split, seed, count, n=18):
    """Equation-aware baseline [N,Q,1] with n interior nodes along each axis."""
    n = _integer(n)
    if not 2 <= n < GRID:
        raise ValueError("control must use a strictly coarser grid")
    batch, _ = _observations(task, split, seed, count)
    return np.stack([_sample(_solve(t, n), q)[:, :1] for t, q in
                     zip(batch["x"], batch["q"])]).astype("f4")


def generate(task, split, seed, count):
    """Labeled panel. For a sealed holdout invoke only after prediction freeze."""
    batch, selected = _observations(task, split, seed, count)
    batch["f"] = np.stack([_features(t, q) for t, q in zip(batch["x"], batch["q"])])
    batch["y"] = np.stack([_solve(t, GRID)[1:-1, 1:-1, 0].reshape(-1, 1)[take]
                           for t, take in zip(batch["x"], selected)]).astype("f4")
    return batch
