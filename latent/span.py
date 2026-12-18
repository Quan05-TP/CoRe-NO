"""Post-score, label-using bounds on recovery of the two-lead increment.

Only Trace is an observable forecast. Every oracle sees the entire hidden
increment separately for each trajectory. The cone permits unbounded
nonnegative weights, a superset of the deployed attenuated mixtures.
The signed span allows cancellations and can fit noise. Its effective
rank divided by 100 is the expected skill for a random isotropic target
independent of the design. No fitted combination is saved for inference.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from chronos import report
from chronos.audit import _check, _encode, _publish, _read, _sha, _unique
from evolve import panel, review
from . import bank


def cone(x, y):
    """Unit columns and unit target. Check primal, dual and complementarity."""
    from scipy.optimize import lsq_linear, nnls

    def assess(w):
        proj = x @ w
        dual = x.T @ (proj - y)
        kkt = max(0., -w.min(), -dual.min(), np.max(np.abs(w * dual)),
                  abs(proj @ (proj - y)))
        return proj, kkt

    try:
        pred, residual = assess(nnls(x, y, maxiter=1000)[0])
        if residual <= 1.e-8:
            return pred, residual
    except (RuntimeError, np.linalg.LinAlgError):
        pass
    w = lsq_linear(x, y, bounds=(0, np.inf), method="bvls",
                   tol=1.e-13, max_iter=1000).x
    pred, residual = assess(w)
    _check(residual <= 1.e-8, "uncertified cone projection")
    return pred, residual


def project(x, y, with_cone=True):
    """One raw increment vector per column, one trajectory per call."""
    _check(x.ndim == 2 and x.shape[0] == len(y) and y.ndim == 1 and
           x.shape[1] > 0 and np.isfinite(x).all() and np.isfinite(y).all(),
           "invalid projection input")
    norms = np.linalg.norm(x, axis=0)
    xn = x / np.where(norms > 0, norms, 1)
    u, s, vt = np.linalg.svd(xn, full_matrices=False)
    rank = int((s > s[0] * np.finfo(float).eps * max(xn.shape)).sum())
    strong = int((s > s[0] * 1.e-3).sum())
    result = {"Single": x[:, np.argmin(((x - y[:, None])**2).sum(0))]}
    dot = (xn.T @ y).clip(0.)
    idx = dot.argmax()
    result["Ray"] = xn[:, idx] * dot[idx]
    c = u.T @ y
    result["Truncated"] = u[:, :strong] @ c[:strong]
    result["Span"] = u[:, :rank] @ c[:rank]
    norm = np.linalg.norm(y)
    kkt = None
    if with_cone:
        if rank and norm:
            pred, kkt = cone(xn[:, norms > 0], y / norm)
            result["Cone"] = pred * norm
        else:
            result["Cone"] = np.zeros_like(y)
    info = dict(rank=rank, strong_rank=strong,
                condition=s[0] / s[rank-1] if rank else None,
                scaled_weight_l1=np.linalg.norm(vt[:rank].T @ (c[:rank] / s[:rank]), 1) / norm
                if norm else None, cone_kkt=kkt)
    return result, info


def metrics(p, y):
    target = (y*y).sum()
    error = ((p-y)**2).sum()
    denom = np.sqrt((p*p).sum() * target)
    return dict(cosine=(p*y).sum() / denom if denom else None,
                relative_mse=error / target if target else None,
                skill=1. - error / target if target else None)


def laws(q, scale):
    z = q[:, :, panel.MASK].astype(float).reshape(len(q), 75)
    z -= z.mean(1, keepdims=True)
    maps = bank._bank(tuple(np.argwhere(panel.MASK).ravel()))[0]
    _check(maps.shape == (44, 75, 200), "unexpected law bank")
    raw = (z @ maps).transpose(1, 0, 2).reshape(len(z), len(maps), 2, 100)
    return (raw[:, :, 1] - raw[:, :, 0]).transpose(0, 2, 1) * scale


def evaluate(task, ids, q, scale, target, with_cone, mu=None):
    truth = target[:, 1] - target[:, 0]
    design = laws(q, scale)
    deployed = bank.predict(q)[0] * scale
    if mu is not None:
        deployed = (deployed + mu).astype("f4").astype(float)
    weights = (truth**2).sum(1)
    detail, rows, info, predictions = [], [], [], {}
    for i, (x, y) in enumerate(zip(design, truth)):
        outputs, d = project(x, y, with_cone)
        info.append(d)
        outputs["Trace"] = deployed[i, 1] - deployed[i, 0]
        for method, pred in outputs.items():
            predictions.setdefault(method, []).append(pred)
            detail.append(dict(task=task, trajectory=ids[i], method=method,
                               uses_labels=method != "Trace", **metrics(pred, y), **d))
    for method, seq in predictions.items():
        pred = np.stack(seq)
        def summary(key, fn):
            arr = [d[key] for d in info if d[key] is not None]
            return fn(arr) if arr else None
        error = ((pred - truth)**2).sum(1)
        valid = weights > 0
        random = np.average([d["rank"] / truth.shape[1] for d in info], weights=weights) if valid.any() else None
        rows.append(dict(task=task, method=method, uses_labels=method != "Trace",
                         **metrics(pred, truth), trajectories=len(ids),
                         mean_skill=(1. - error[valid] / weights[valid]).mean() if valid.any() else None,
                         mean_change_rmse=np.sqrt(error / truth.shape[1]).mean(),
                         median_rank=summary("rank", np.median),
                         median_strong_rank=summary("strong_rank", np.median),
                         median_condition=summary("condition", np.median),
                         median_scaled_weight_l1=summary("scaled_weight_l1", np.median),
                         span_isotropic_skill=random, max_cone_kkt=summary("cone_kkt", max)))
    return rows, detail


def run(raw, public, root):
    try:
        import scipy.optimize
        version = scipy.__version__
    except ImportError:
        version = None
    seal = _read(root / "seal.json")
    scored = _read(root / "scored.json")
    stamp = json.loads(seal, object_pairs_hook=_unique)
    receipt = json.loads(scored, object_pairs_hook=_unique)
    _check(receipt["seal"] == _sha(seal) and set(stamp["predictions"]) == set(receipt["scores"])
           and stamp["predictions"], "missing or mismatched scores")
    _check(review._sources(raw, stamp["counts"]) == stamp["sources"], "changed source")
    targets = review._targets(raw, stamp)
    rows, detail = [], []
    for task, (y, ids) in targets.items():
        *_, q, mu, scale, pins = panel.fetch(public, task)
        name = task + ".test.npz"
        with np.load(raw / name, allow_pickle=False) as r, np.load(public / name, allow_pickle=False) as p:
            _check(np.array_equal(r["x"][:, :, panel.MASK], p["readings"]), "query mismatch")
        a, b = evaluate(task, ids, q, scale, y, version is not None, mu)
        rows.extend(a)
        detail.extend(b)
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        packets = {}
        for name, table in (("span.csv", rows), ("span_detail.csv", detail)):
            report._csv(stage / name, table)
            packets[name] = (stage / name).read_bytes()
        note = dict(seal=_sha(seal), scored_sha256=_sha(scored), scipy=version,
                    bank=panel.sha(bank.__file__), public_manifest=panel.sha(public / "manifest.json"),
                    outputs={name: _sha(b) for name, b in packets.items()},
                    methods="Post-score per-trajectory label oracles except Trace. No model selection.")
        packets["span_audit.json"] = _encode(note)
        publish = stage / "publish"
        publish.mkdir()
        for name, data in packets.items():
            _publish(root / name, data, publish)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "public", "root"):
        parser.add_argument(arg, type=Path)
    for row in run(**vars(parser.parse_args())):
        print(row["task"], row["method"], row["cosine"], row["relative_mse"])
