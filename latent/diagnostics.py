"""Secondary diagnostics after scoring. Run python -m latent.diagnostics RAW ROOT.

Skill is 1 minus the predicted increment MSE divided by the zero-increment
MSE. The pooled version weights by motion energy, while mean_skill gives each
moving trajectory equal weight. Pointwise 95% intervals for pooled skill use
paired trajectory, physical-block and crossed-seed bootstrap samples. A draw
with zero denominator makes its interval undefined.

Uncertainty is marginal per field value. Coverage and widths use Gaussian
intervals. No assumption is made about the covariance between lead errors.
Risk by uncertainty compares per-trajectory field RMSE averaged over seeds,
ranking by RMS predicted standard deviation. These are descriptive checks.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from chronos import report
from chronos.audit import _check, _encode, _publish, _read, _sha, _unique
from evolve import review


def _load(raw, root):
    seal = _read(root / "seal.json")
    stamp = json.loads(seal, object_pairs_hook=_unique)
    receipt = json.loads(_read(root / "scored.json"), object_pairs_hook=_unique)
    _check(receipt["seal"] == _sha(seal), "changed seal")
    rebuilt, preds = review._inventory(raw, root, stamp["tasks"], stamp["arms"], stamp["seeds"])
    _check(rebuilt == stamp, "changed source, forecasts or scoring code")
    targets = review._targets(raw, stamp)
    folder = root / "scores"
    _check(not folder.is_symlink() and set(receipt["scores"]) == set(preds) ==
           {p.name for p in folder.glob("*.npz")}, "score inventory mismatch")
    var_dir = root / "var"
    _check(not var_dir.is_symlink() and {p.name for p in var_dir.glob("*.npz")} <= set(preds),
           "unexpected variances")
    var, pins = {}, {}
    for name, pred in preds.items():
        y, ids = targets[name.split(".")[0]]
        data = _read(folder / name)
        _check(_sha(data) == receipt["scores"][name], "changed score " + name)
        with np.load(BytesIO(data), allow_pickle=False) as scores:
            _check(tuple(scores["group"]) == ids and
                   all(np.array_equal(scores[k], v) for k, v in review._metrics(pred, y).items()),
                   "invalid score " + name)
        timing = (root / "timing" / name).with_suffix(".json")
        if timing.exists():
            item = json.loads(_read(timing), object_pairs_hook=_unique)
            _check(item["prediction_sha256"] == stamp["predictions"][name], "forecast receipt " + name)
            pin = item.get("variance_sha256", item.get("var_sha256"))
        else:
            pin = None
        path = var_dir / name
        if path.exists() or pin is not None:
            data = _read(path)
            pins[name] = _sha(data)
            _check(pin is None or pin == pins[name], "changed variance " + name)
            with np.load(BytesIO(data), allow_pickle=False) as packet:
                v = packet["var"]
            _check(v.shape == pred.shape and v.dtype.kind == "f" and
                   np.isfinite(v).all() and (v >= 0).all(), "invalid variance " + name)
            var[name] = v
    return stamp, receipt, targets, preds, var, pins


def _tail(risk, sd):
    """Mean risk in the lowest uncertainty quartile, splitting ties equally."""
    n = (len(sd) + 3) // 4
    boundary = np.partition(sd, n - 1)[n - 1]
    low = sd < boundary
    return (risk[low].sum() + (n - low.sum()) * risk[sd == boundary].mean()) / n


def uncertainty(error, variance):
    sd = np.sqrt(variance)
    z = 1.6448536269514722
    # Only the density needs a positive floor. Coverage uses the reported SD.
    v = np.maximum(variance, 1.e-24)
    nll = 0.5 * (np.log(2 * np.pi) + np.log(v) + error**2 / v)
    risk = np.sqrt((error**2).mean((2, 3))).mean(0)
    scale = np.sqrt(variance.mean((0, 2, 3)))
    return dict(coverage90=(np.abs(error) <= z * sd).mean(),
                coverage95=(np.abs(error) <= 1.959963984540054 * sd).mean(),
                mean_sd=sd.mean(), width90=2 * z * sd.mean(), nll=nll.mean(),
                floor_fraction=(variance < 1.e-24).mean(),
                risk_low25=_tail(risk, scale), risk_high25=_tail(risk, -scale),
                risk_all=risk.mean())


def _pooled(delta, truth):
    rms = np.sqrt((delta**2).mean())
    norm = np.sqrt((truth**2).mean())
    ratio = rms / norm if norm else None
    cos = (delta * truth).mean() / (rms * norm) if rms and norm else None
    mse = ((delta - truth)**2).mean() / norm**2 if norm else None
    # Minimum possible error under one global *nonnegative* rescaling of motion.
    # This uses labels only as a mathematical bound, never as a forecast.
    floor = 1 - min(1., max(0., cos or 0.))**2 if norm else None
    return dict(relative_rms=ratio, cosine=cos, relative_mse=mse,
                pooled_skill=1 - mse if norm else None, direction_floor=floor,
                amplitude_excess=mse - floor if norm else None)


def compare(task, labels, arms, y, forecasts, draws):
    truth = y[:, 1] - y[:, 0]
    energy = (truth**2).mean(-1)
    valid = energy > 0
    rows, detail, losses = [], [], []
    for arm, pred in zip(arms, forecasts):
        delta = pred[:, :, 1] - pred[:, :, 0]
        loss = ((delta - truth)**2).mean(-1)
        losses.append(loss)
        mse = loss.mean(0)
        skills = 1. - mse[valid] / energy[valid]
        rows.append(dict(task=task, arm=arm, **_pooled(delta, truth),
                         moving=int(valid.sum()), trajectories=len(labels),
                         mean_skill=skills.mean() if skills.size else None,
                         median_skill=np.median(skills) if skills.size else None))
        for i, group in enumerate(labels):
            detail.append(dict(task=task, arm=arm, trajectory=group,
                               mse=mse[i], zero_mse=energy[i],
                               skill=1 - mse[i] / energy[i] if valid[i] else None))
    losses.append(np.broadcast_to(energy, losses[0].shape))
    samples, blocks = report._draw(task, labels, np.stack(losses), draws)
    for idx, row in enumerate(rows):
        row["blocks"] = blocks
        for kind in ("main", "block", "crossed"):
            draw = samples[kind]
            limits = (None, None)
            if (draw[:, -1] > 0).all():
                limits = np.quantile(1 - draw[:, idx] / draw[:, -1], [.025, .975])
            row[kind + "_lo95"], row[kind + "_hi95"] = limits
    return rows, detail


def diagnose(raw, root, draws=10000):
    stamp, receipt, targets, preds, var, pins = _load(raw, root)
    motion, detail, intervals = [], [], []
    for task, (y, ids) in targets.items():
        forecasts = []
        for arm in stamp["arms"]:
            keys = [f"{task}.{arm}.{s}.npz" for s in stamp["seeds"]]
            pred = np.stack([preds[k] for k in keys]).astype(float)
            forecasts.append(pred)
            if any(k in var for k in keys):
                _check(all(k in var for k in keys), "partial variance seeds " + task + " " + arm)
                v = np.stack([var[k] for k in keys]).astype(float)
                intervals.append(dict(task=task, arm=arm, **uncertainty(pred - y, v)))
        m, d = compare(task, ids, stamp["arms"], y, forecasts, draws)
        motion.extend(m)
        detail.extend(d)
    tables = {"motion.csv": motion, "trajectory_skill.csv": detail}
    if intervals:
        tables["uncertainty.csv"] = intervals
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        packets = {}
        for name, rows in tables.items():
            report._csv(stage / name, rows)
            packets[name] = (stage / name).read_bytes()
        audit = dict(seal=receipt["seal"], scored_sha256=_sha(_read(root / "scored.json")),
                     variance_sha256=pins, draws=draws, bootstrap_seed=report.BOOT,
                     outputs={name: _sha(bits) for name, bits in packets.items()})
        packets["diagnostics.json"] = _encode(audit)
        publish = stage / "publish"
        publish.mkdir()
        for name, bits in packets.items():
            _publish(root / name, bits, publish)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(diagnose(args.raw, args.root)["outputs"])
