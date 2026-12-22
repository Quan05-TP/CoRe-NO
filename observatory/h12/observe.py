"""Retrospective, fixed-reader diagnostics for the sealed H12 acquisition arms.

Only the recorded actions are evaluated. All arms share the ten pilot
histories, recovered from Geometry after checking FP32 consistency. Each
75-value reader sees its own histories. The pilot and complete readers
re-estimate the H11 law mixture independently. No label enters a prediction.

sign_mse uses the posterior mean sign of each of the 16 orthonormal DCT
coefficients of central change. Sign(0) is zero. The same pilot-predicted
energy fractions weight all arms within a trajectory. sign_gain is pilot
loss minus the complete reader's loss. expected_gain is the H12 predicted
reduction before switching cost for the chosen block. Its direct empirical
counterpart, affine_gain, uses the unbounded affine sign update from H12's
derivation. A temporally static pilot disables that update. The complete
reader still consumes all the observations. Gains may be negative.

center is mean trajectory RMSE over the 16 cells. skill and amplitude use
pooled energy as in H11. skill_gain_pp compares 75 readings against 50.
skill_vs_fixed_pp compares 75 against 75. These are descriptive diagnostics
of one analytic reader, independent of the trained reconstructor's scores.
"""
from functools import lru_cache

import numpy as np

from observatory import design
from observatory.h11 import policy as old
from . import policy


@lru_cache(maxsize=1)
def _constants():
    first, layouts, extra, pilot, extensions, complete, var = policy._bank()
    table, _ = old._table()
    future = np.column_stack((old.CENTER, np.full(16, 2)))
    cov = old._response(table, future) - old._response(table, future-[0, 0, 1])
    basis = policy._modes()
    parameters = []
    for xy, params in zip(layouts, complete):
        ad = old._response(table, old._history(xy))
        post = cov - ad.transpose(0, 2, 1) @ params[2]
        v = np.diagonal(basis.T @ post @ basis, axis1=-2, axis2=-1)
        if np.min(v) <= 0:
            raise ValueError("nonpositive conditional variance")
        parameters.append((params, v))
    return first, layouts, extra, (pilot, var), extensions, parameters


def _indices(layouts, coords):
    match = (layouts[:, None] == coords[:, :, None]).all(-1)
    if not (match.sum(2) == 1).all():
        raise ValueError("missing coordinates")
    return match.argmax(2)


def _unpack(q, n):
    first, layouts, extra = _constants()[:3]
    if (not np.array_equal(q["first"], first)
            or not np.array_equal(q["layouts"], layouts)):
        raise ValueError("inconsistent acquisition menu")
    num = len(policy.ARMS)*n
    k = np.asarray(q["layout"])
    if (k.shape != (num,) or k.dtype.kind not in "iu"
            or np.any(k >= len(layouts)) or np.any(k < 0)):
        raise ValueError("invalid layout index")
    ids = dict(zip(policy.ARMS, k.reshape(-1, n)))
    if (np.any(ids["Geometry"] != 0) or np.ptp(ids["Fixed"])
            or np.any(ids["H11"] >= len(old.NAMES))):
        raise ValueError("invalid policy order or layout")
    z, mu, sd = (np.asarray(q[a], dtype=float) for a in ("z", "mu", "sd"))
    if (z.shape != (num, 5, 15) or mu.shape != (num, 1, 1)
            or sd.shape != mu.shape or np.any(sd <= 0)
            or not all(np.isfinite(a).all() for a in (z, mu, sd))):
        raise ValueError("invalid station histories")
    raw = z*sd + mu
    at = _indices(layouts, first[None])[k, None, :]
    subset = np.take_along_axis(raw, at, axis=2)
    # Each stored pilot value has undergone one FP32 rounding in the
    # coordinates of its own layout. Include FP64 inversion roundoff.
    tol = np.finfo("f").eps*np.abs(subset-mu) + 8*np.finfo(float).eps*np.abs(mu)
    ref = policy.ARMS.index("Geometry")
    subset = subset.reshape(-1, n, 5, 10)
    tol = tol.reshape(-1, n, 5, 10)
    if np.any(np.abs(subset-subset[ref]) > tol + tol[ref]):
        raise ValueError("inconsistent pilots across arms")
    add = np.take_along_axis(raw, _indices(layouts, extra)[k, None, :], axis=2)
    return subset[ref], ids, raw.reshape(-1, n, 5, 15), add.reshape(-1, n, 5, 5)


def _reader(raw, params):
    # Normalize each reader on its own observed window before inferring
    # scale, and undo this scale for the center change in data units.
    a = raw - raw.mean((1, 2), keepdims=True)
    scale = np.sqrt(np.mean(a*a, (1, 2), keepdims=True))
    scale = np.where(scale > 0, scale, 1.)
    z, w, s, d = old._evidence(a/scale, params[0])
    m = d @ policy._modes()
    v = s[..., None]*params[1]
    sign, slope = policy._sign(m, v)
    p = w[..., None]
    mean_sign = (p*sign).sum(1)
    pred = (p*d).sum(1)*scale[:, 0]
    energy = (p*(m*m+v)).sum(1)
    weight = energy/energy.sum(1, keepdims=True)
    return pred, mean_sign, weight, (z, w, s, sign-mean_sign[:, None], slope)


def _affine(state, weight, pilot, add, extension):
    """Score the affine estimator that the acquisition objective assumes."""
    z, w, scale, centered, slope = state
    coeff, bb, bd = extension
    b = (z @ coeff).transpose(1, 0, 2)
    mean = (b*w[..., None]).sum(1, keepdims=True)
    b = b-mean
    left = (b*w[..., None]).transpose(0, 2, 1)
    v = old._within(w*scale, bb) + left @ b
    cross = np.einsum("nlm,lim->nim", (w*scale)[..., None]*slope,
                      bd @ policy._modes()) + left @ centered
    coeff = np.linalg.solve(v, cross)
    gain = ((cross*coeff).sum(1)*weight).sum(1)
    mu = pilot.mean((1, 2), keepdims=True)
    rms = np.sqrt(np.mean((pilot-mu)**2, (1, 2), keepdims=True))
    residual = ((add-mu)/np.where(rms > 0, rms, 1.)).reshape(len(add), 25)-mean[:, 0]
    delta = np.einsum("ni,nij->nj", residual, coeff)
    static = np.ptp(z.reshape(-1, 5, 10), axis=1).max(1) < 1.e-8
    gain[static] = 0.
    delta[static] = 0.
    return delta, gain


def _predict(q, n):
    pilot, ids, raw, added = _unpack(q, n)
    _, _, _, params, extensions, complete = _constants()
    pred, sign, weight, state = _reader(pilot, params)
    out = {"Pilot": (pred, sign, sign, np.zeros(n))}
    for i, name in enumerate(policy.ARMS):
        field, updated = np.empty_like(pred), np.empty_like(sign)
        delta, gain = np.empty_like(sign), np.empty(n)
        for k in np.unique(ids[name]):
            ix = ids[name] == k
            field[ix], updated[ix] = _reader(raw[i, ix], complete[k])[:2]
            delta[ix], gain[ix] = _affine(tuple(a[ix] for a in state), weight[ix],
                                          pilot[ix], added[i, ix], extensions[k])
        out[name] = field, updated, sign+delta, gain
    return out, weight, ids


def diagnose(q, y, task):
    """Return six rectangular CSV rows. q includes cache first and layouts.

    y is in the original N x 2 x 100 label archive scale, without any
    query-layout normalization. Call only after prediction verification.
    """
    y = np.asarray(y)
    if y.ndim != 3 or y.shape[1:] != (2, 100) or not len(y):
        raise ValueError("expected [N,2,100] label array")
    n = len(y)
    predictions, weight, ids = _predict(q, n)
    truth = design._center(y, n)
    energy = np.mean(truth**2)
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("undefined change energy")
    target = np.sign(truth @ policy._modes())

    def risk(s):
        return np.sum(weight*(s-target)**2, axis=1)

    baseline = risk(predictions["Pilot"][1])
    rows = []
    for name, (pred, sign, affine, gain) in predictions.items():
        err = np.mean((pred-truth)**2, axis=1)
        loss = risk(sign)
        row = dict(task=task, policy=name, n=n, readings=50 if name == "Pilot" else 75,
                   center=np.sqrt(err).mean(), skill=100*(1-err.mean()/energy),
                   amplitude=np.sqrt(np.mean(pred**2)/energy),
                   sign_mse=loss.mean(), sign_gain=(baseline-loss).mean(),
                   expected_gain=gain.mean(), affine_gain=(baseline-risk(affine)).mean(),
                   sign_improved_pct=100*np.mean(loss < baseline),
                   sign_worse_pct=100*np.mean(loss > baseline))
        for ref in ("Geometry", "Fixed"):
            row["changed_"+ref.lower()+"_pct"] = (
                100*np.mean(ids[name] != ids[ref]) if name in ids else "")
        for k in range(len(policy.NAMES)):
            row[f"layout_{k}"] = int(np.sum(ids[name] == k)) if name in ids else 0
        rows.append(row)
    fixed = next(r["skill"] for r in rows if r["policy"] == "Fixed")
    for row in rows:
        row["skill_gain_pp"] = row["skill"]-rows[0]["skill"]
        row["skill_vs_fixed_pp"] = row["skill"]-fixed if row["policy"] != "Pilot" else ""
        if any(not np.isfinite(x) for x in row.values() if not isinstance(x, str)):
            raise ValueError("nonfinite diagnostics")
    return rows
