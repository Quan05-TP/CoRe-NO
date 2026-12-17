"""Development-only constant-vorticity continuation in a driven square.

For a signed input history use elapsed time and accumulated travel
as two clocks. The spatial hypothesis is specific to one vortex, with channel
order pressure-like, positive transported scalar, speed. The two channel
scales and the pressure gauge are fitted, not supplied by a simulator.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

from time import perf_counter
from pathlib import Path
import json

import numpy as np

from . import geometry_response as old


def drivers(s, z, *, clock=True):
    """Exact exponential memory for piecewise-constant interval velocities."""
    n = len(s["x"])
    x = np.vstack((s["x"][:, :, 2], z["x"][:, :, 2])).astype(float)
    if np.abs(x[:n, -1]).mean() <= 0:
        raise ValueError("nonzero forcing scale required")
    u = x/np.abs(x[:n, -1]).mean()
    f, g, _ = old.memory_basis(s, z)
    if not clock:
        return f, g
    lag = np.linspace(1., 0., u.shape[1])
    scales = .025*2.**np.arange(6)
    w = np.exp(-lag[None]/scales[:, None])
    regular = u@(w/w.sum(1, keepdims=True)).T
    speed = .5*(u[:, 1:]+u[:, :-1])
    distance = np.cumsum(np.abs(speed[:, ::-1]), axis=1)[:, ::-1]/speed.shape[1]
    path = np.pad(distance, ((0, 0), (0, 1)))
    retain = np.exp(-path[:, None]/scales[None, :, None])
    advected = (np.diff(retain, axis=2)*speed[:, None]).sum(-1) + retain[:, :, 0]*u[:, :1]
    memory = np.vstack((f, g))[:, 2:4]/np.sqrt(2.)
    a = np.column_stack((u[:, -1], regular, u.mean(1), advected, memory))
    i, j = np.triu_indices(a.shape[1])
    features = np.column_stack((np.ones(len(a)), a, .25*a[:, i]*a[:, j]))
    return features[:n], features[n:]


def site_fields(s, z, *, transformed=True, share=True, clock=True, select=False):
    """Estimate the trace at each exterior support location, never hidden data.

    Signed roots express a quadratic scalar in units of a first-order
    response. For incomplete coverage use a shared normalized driver law
    as the ridge prior, separately for each channel.
    """
    X, Z = drivers(s, z, clock=clock)
    n = len(X)
    q, idx = np.unique(s["q"].reshape(-1, 2), axis=0, return_inverse=True)
    q = q.astype(float)
    index = np.arange(n)[:, None], idx.reshape(s["w"].shape)
    m = np.zeros((n, len(q)), bool)
    m[index] = True
    if m.sum() != s["w"].size or m.sum(0).min() < 4:
        raise ValueError("require unique sites with at least four references")
    y = np.zeros((n, len(q), 3))
    y[index] = s["y"]
    if transformed:
        y[..., :2] = np.sign(y[..., :2])*np.sqrt(abs(y[..., :2]))
    partial = not m.all()
    lam = np.array([.001, .0001, .0001]) if clock else np.full(3, .001)
    if partial:
        lam[:] = .001
    if select:
        # PRESS compares support-only predictions with the same driver basis.
        if share or transformed:
            raise ValueError("selection is a separate raw ridge control")
        grid = 10.**np.arange(-5, 1)
        loss = np.zeros((len(grid), 3))
        for rows in np.unique(m.T, axis=0):
            sites = (m == rows[:, None]).all(0)
            weight = np.exp(-(np.linalg.norm(q[sites]-.5, axis=1)/.32)**6)
            gram = X[rows]@X[rows].T
            for j, reg in enumerate(grid):
                inv = np.linalg.inv(gram+reg*np.eye(len(gram)))
                residual = np.einsum("ij,jsc->isc", inv, y[rows][:, sites])
                residual /= np.diag(inv)[:, None, None]
                loss[j] += weight@(residual**2).sum(0)
        lam = grid[loss.argmin(0)]
    prior = np.zeros((n, len(q), 3))
    out = np.zeros((len(Z), len(q), 3))
    if partial and share:
        # Rank-one template, fitted only at measured entries. Exterior
        # points nearest the reconstruction region dominate its shape.
        weight = np.exp(-(np.linalg.norm(q-.5, axis=1)/.32)**6)
        weight /= weight.sum()
        for j in range(3):
            target = y[..., j]
            b = target.sum(0)/m.sum(0)
            for _ in range(16):
                w = weight/np.maximum(b*b, max(.1*np.mean(b*b), 1.e-14))
                diag = np.sqrt((m@(w*b*b)).clip(1.e-12))
                A = X*diag[:, None]
                rhs = target@(w*b)/diag
                coef = A.T@np.linalg.solve(A@A.T+lam[j]*np.eye(n), rhs)
                u = X@coef
                b = (u@target)/((u*u)@m).clip(1.e-12)
            prior[..., j] = np.outer(u, b)
            out[..., j] = np.outer(Z@coef, b)
    # Dual solves have order at most the number of references.
    for rows in np.unique(m.T, axis=0):
        sites = (m == rows[:, None]).all(0)
        a = X[rows]
        values = (y-prior)[rows][:, sites]
        for j in range(3):
            coef = np.linalg.solve(a@a.T+lam[j]*np.eye(len(a)), values[..., j])
            out[:, sites, j] += (Z@a.T)@coef
    if transformed:
        out[..., :2] *= np.abs(out[..., :2])
    return q, out


def square_modes(t):
    """Analytic central expansion of Delta psi=2 with constant square walls.

    In coordinates x=4(q-.5) the square half-width is a=2. Separation of
    variables gives y^2 + sum F_m cosh(k_m x) cos(k_m y) up to a constant.
    Keep the first three fourfold harmonics in the central disk only.
    """
    m = np.arange(32)
    k = (m+.5)*np.pi/2.
    f = 2.*(-1.)**m/(k**3*np.cosh(2.*k))
    z = t[:, 0]+1j*t[:, 1]
    psi = .5*np.sum(t*t, axis=1)
    grad = t.copy()
    for order, denom in [(4, 24.), (8, 40320.), (12, 479001600.)]:
        coeff = np.sum(f*k**order)/denom
        psi += coeff*(z**order).real
        d = order*coeff*z**(order-1)
        grad += np.column_stack((d.real, -d.imag))
    return psi, grad


def equilibrium(q, query, field, *, coupled=True, scalar=False, move=True):
    """Fit one rotational core with a shared linear streamfunction tilt.

    For a constant-vorticity interior, speed scales as |grad psi| and
    pressure as 4 psi - |grad psi|^2 up to its offset and scale. The latter
    is a steady Euler closure, not an exact assertion about this simulation.
    Estimate the tilt by variable projection with a weak zero-tilt prior.
    """
    a, b = 4.*(q-.5), 4.*(query-.5)
    pa, ga = square_modes(a)
    pb, gb = square_modes(b)
    n = len(field)
    w = np.exp(-np.minimum((np.linalg.norm(a, axis=1)/1.35)**6, 30.))
    w /= w.sum()
    pressure = field[..., 0]
    speed = field[..., 2].clip(0.)
    loc = np.zeros((n, 2))

    def evaluate(t, potential, gradient):
        v = gradient[None]-loc[:, None]
        psi = potential[None]-loc@t.T
        norm = np.linalg.norm(v, axis=2)
        return psi, norm, 4.*psi-norm**2, v

    def center(v):
        return v-(v@w)[:, None]

    def scale(h, y):
        return ((h*y)@w/((h*h)@w).clip(1.e-12))[:, None]

    for it in range(5):
        psi_a, u, p, v = evaluate(a, pa, ga)
        p0 = center(p)
        amp = scale(u, speed).clip(1.e-10)
        curv = scale(p0, center(pressure)).clip(1.e-10)
        if not move or it == 4:
            break
        # Orthogonalize the tilt derivative against nuisance amplitudes
        # (and the unknown additive pressure gauge).
        def reduced(h, d):
            return d-h[..., None]*np.stack([scale(h, j) for j in d.transpose(2,0,1)], axis=2)
        jac = reduced(u, -v/u[..., None].clip(1.e-9))
        residual = speed/amp-u
        H = (jac.transpose(0, 2, 1)*w)@jac
        rhs = np.einsum("bki,bk,k->bi", jac, residual, w)
        if coupled:
            dp = 2.*v-4.*a
            dp -= np.einsum("bki,k->bi", dp, w)[:, None]
            jac = reduced(p0, dp)
            residual = center(pressure)/curv-p0
            # Divide the squared pressure residual by four because the
            # linearized radial speed response is half the pressure response.
            H += .25*(jac.transpose(0, 2, 1)*w)@jac
            rhs += .25*np.einsum("bki,bk,k->bi", jac, residual, w)
        loc += np.linalg.solve(H+.1*np.eye(2), (rhs-.1*loc)[..., None])[..., 0]
        loc *= np.minimum(1., .20/np.linalg.norm(loc, axis=1).clip(1.e-9))[:, None]
    psi, v, p_b, _ = evaluate(b, pb, gb)
    pressure_out = (pressure@w)[:, None]+curv*(p_b-(p@w)[:, None])
    speed_out = amp*v
    if scalar:
        # A transported scalar can have a leading streamline component
        # plus a weak directional gradient. Keep a free center value.
        def basis(t, potentials):
            return np.stack((np.ones_like(potentials), 2.*potentials,
                             *np.broadcast_to(t.T[:, None], (2, n, len(t)))), axis=2)
        X, Z = basis(a, psi_a), basis(b, psi)
        T = X.transpose(0, 2, 1)*w
        coef = np.linalg.solve(T@X+np.diag([0., .0001, .02, .02]),
                               T@field[..., 1:2])
        scalar_out = (Z@coef)[..., 0].clip(0.)
    else:
        scalar_out = old.core_continuation(q, query, field[..., 1:2], [False])[..., 0]
    return np.stack((pressure_out, scalar_out, speed_out), axis=2), loc


# Compare a raw and a lifted ridge, each with identical driver and flow priors.
# On complete layouts lifted_ridge is exactly the proposed estimator.
PRIMARY = "equilibrium"
ARMS = {
    PRIMARY: {},
    "raw_ridge": dict(transformed=False, share=False),
    "selected_ridge": dict(transformed=False, share=False, select=True),
    "lifted_ridge": dict(share=False),
    "raw_pool": dict(transformed=False),
    "no_flow": dict(flow=False),
    "speed_only": dict(coupled=False),
    "no_tilt": dict(move=False),
    "stream_scalar": dict(scalar=True),
    "old_driver": dict(clock=False),
    "old_ridge": {},
    "old_shared": {},
}
BATCHES = {"A": tuple(range(86401, 86413)), "B": tuple(range(87901, 87913))}
LAYOUTS = ("full", "fixed", "complement")


def evaluate(s, z, arm=PRIMARY):
    old.checked(s, z)
    if (s["y"].shape[-1] != 3 or np.any(s["y"][..., 1:] < 0.)
            or np.any(np.max(abs(s["q"]-.5), axis=2) <= np.sqrt(.2)/2.)
            or np.any(np.max(abs(z["q"]-.5), axis=2) > np.sqrt(.2)/2.)):
        raise ValueError("expected sparse exterior and withheld LDC center")
    if arm in ("old_ridge", "old_shared"):
        return old.evaluate(s, z, pool=arm == "old_shared")[0], {}
    params = ARMS[arm].copy()
    opts = {key: params.pop(key) for key in ("transformed", "share", "clock", "select")
            if key in params}
    q, h = site_fields(s, z, **opts)
    r = z["q"][0].astype(float)
    if not params.pop("flow", True):
        return old.core_continuation(q, r, h, [False, False, True]), {}
    prediction, tilt = equilibrium(q, r, h, **params)
    return prediction, dict(tilt_mean=tilt.mean(0).tolist(),
                            tilt_sd=tilt.std(0).tolist(),
                            tilt_clipped=int((np.linalg.norm(tilt, axis=1) > .19999).sum()))


def predict(s, z):
    return evaluate(s, z)[0]


def run(root, out):
    from .geometry_response_run import dataset, score, reference, digest, paths, fingerprint
    from .geometry_response_report import paired, write

    files = list(paths(root, "LDC")) + [
        Path(__file__).with_name(name+".py") for name in
        ("cavity_equilibrium", "geometry_response", "geometry_response_run",
         "geometry_response_report", "shared_center", "hxldc_center", "block_data", "spatial_data")]
    def pins():
        return {str(p.parent.name)+"/"+p.name: digest(p) for p in files}
    plan = dict(hashes=pins(), scope="LDC train and previously explored development center",
                batches=BATCHES, layouts=LAYOUTS, primary=PRIMARY, arms=ARMS, references=16,
                objects=154, sensors=0, cap_seconds=60, threads=1, points=841,
                metric="equal-object mean RMSE normalized by sparse train channel SD",
                comparison="raw and selected ridge share both clocks and square vortex basis",
                limitation="lifted_ridge and equilibrium coincide on full and fixed panels")
    out.mkdir(parents=True, exist_ok=False)
    (out/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    train, z, labels, sd, g = dataset(root, "LDC")
    summary = []
    with (out/"rows.jsonl").open("x", encoding="utf8") as f:
        for batch, seeds in BATCHES.items():
            for layout in LAYOUTS:
                rows = {arm: [] for arm in ARMS}
                for seed in seeds:
                    s = reference(train, seed, layout)
                    meta = dict(batch=batch, layout=layout, seed=seed, order=fingerprint(g),
                                inputs=fingerprint(s["x"], s["q"], s["y"], z["x"], z["q"]))
                    for arm in np.random.default_rng(seed).permutation(list(ARMS)):
                        start = perf_counter()
                        prediction, diagnostics = evaluate(s, z, arm)
                        elapsed = perf_counter()-start
                        if not 0 < elapsed <= 60.:
                            raise ValueError("budget exceeded")
                        row = dict(meta, arm=arm, seconds=elapsed, diagnostics=diagnostics,
                                   **score(prediction, labels, sd))
                        rows[arm].append(row)
                        f.write(json.dumps(row, allow_nan=False)+"\n")
                    if layout != "complement":
                        if rows[PRIMARY][-1]["groups"] != rows["lifted_ridge"][-1]["groups"]:
                            raise ValueError("equivalent predictors disagree")
                    f.flush()
                losses = {k: np.array([r["groups"] for r in v]) for k, v in rows.items()}
                for name in rows:
                    comparison = paired(losses[PRIMARY], losses[name])
                    ch = np.mean([r["channels"] for r in rows[name]], axis=0)
                    delta = (losses[PRIMARY]-losses[name]).mean(0)
                    worst = int(np.argmax(delta))
                    summary.append(dict(batch=batch, layout=layout, arm=name, **comparison,
                                        channel1=ch[0], channel2=ch[1], channel3=ch[2],
                                        worst_object=worst, worst_excess=delta[worst],
                                        median_seconds=np.median([r["seconds"] for r in rows[name]])))
                print(batch, layout, {k: round(v.mean(), 6) for k, v in losses.items()}, flush=True)
    if pins() != plan["hashes"]:
        raise ValueError("inputs changed")
    write(out/"summary.csv", summary)
    (out/"complete").write_text(digest(out/"rows.jsonl"), encoding="utf8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.out)
