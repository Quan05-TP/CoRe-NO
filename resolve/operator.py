"""Same 75 observations, no system identifiers. All inputs in exterior-normalized units."""
import numpy as np

from evolve import panel
from latent import bank
from phase import propagate, spectrum
from .game import robust, solve


def split(y):
    return y.mean(-2), y[..., 1, :] - y[..., 0, :]


def join(mid, delta):
    return np.stack([mid - .5*delta, mid + .5*delta], axis=-2)


def evidence(q):
    """Preserve candidates supported by either fixed-origin probes or likelihood."""
    z = np.asarray(q[:, :, panel.MASK], dtype=float).reshape(len(q), 75)
    if not len(z) or not np.isfinite(z).all():
        raise ValueError("invalid readings")
    mu = z.mean(1, keepdims=True)
    z -= mu
    maps, prec, det, _, _, probe, _ = bank._bank(tuple(np.argwhere(panel.MASK).ravel()))
    e = np.einsum("lij,ij->il", z@prec, z)/74
    ll = -.19*(det + 74*np.log(e.clip(1.e-15)))
    residual = (z[:, :45]@probe - z[:, 45:]).transpose(1, 0, 2).reshape(len(z), -1, 2, 15)
    mid, delta = split(residual)
    scores = [ll]
    for a in (mid, delta):
        scores.append(-np.mean(a*a, 2))
    paths = (z@maps).transpose(1, 0, 2).reshape(len(z), -1, 2, 100)
    return paths+mu[:, None, :, None], np.stack(scores, axis=1)


def shortlist(scores, k=3):
    if not 1 <= k <= scores.shape[-1] or not np.isfinite(scores).all():
        raise ValueError("invalid selection")
    return np.unique(np.argsort(-scores, axis=-1, kind="stable")[..., :k])


def controls(q):
    out = {a: bank.predict(q, mode)[0] for a, mode in (
        ("Trace", "full"), ("TraceOff", "no_trace"), ("DriftOff", "no_direction"),
        ("Unshrunk", "no_shrink"))}
    out.update(Spectrum=propagate.predict(q)[0], Transport=spectrum.predict(q)[0])
    return out


def predict(q, k=3):
    """Return control actions, preregisterable primary, diagnostics and ablations."""
    paths, scores = evidence(q)
    arms = controls(q)
    base = split(arms["Trace"])
    others = split(np.stack([v for a, v in arms.items() if a != "Trace"], axis=1))
    log = []
    for name in ("Robust", "Center", "Single", "LikelihoodOnly", "MeanLaw", "NoChange"):
        arms[name] = []
    for i, y in enumerate(paths):
        idx = shortlist(scores[i], k)
        small = shortlist(scores[i, :1], k)
        record = dict(count=int(len(idx)), laws=idx.tolist())
        out = {a: [] for a in ("Robust", "Center", "Single", "LikelihoodOnly")}
        for j, key in enumerate(("mid", "delta")):
            target = split(y)[j]
            anchor = base[j][i]
            support = target[idx]
            rivals = others[j][i]
            if j == 1:
                rivals = np.vstack((rivals, np.zeros_like(anchor)))
            act, info = robust(support, anchor, rivals)
            direct, _ = robust(support, anchor, [])
            simple, _ = robust(target[small], anchor, rivals)
            center = solve(support)
            record[key] = dict(**info, radius2=center.upper, lower2=center.lower,
                               worst_law=int(idx[center.worst]),
                               movement=float(np.mean((act-anchor)**2)))
            for a, v in zip(out, (act, center.action, direct, simple)):
                out[a].append(v)
        for a in out:
            arms[a].append(join(*out[a]))
        arms["MeanLaw"].append(y[idx].mean(0))
        arms["NoChange"].append(join(base[0][i], np.zeros_like(base[1][i])))
        log.append(record)
    return {k: np.asarray(v) for k, v in arms.items()}, log
