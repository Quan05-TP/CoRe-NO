"""Pre-score local dispersion and split conformal diagnostics for Resolve.

    python -m ident.confidence fit CACHE ROOT OUT
    python -m ident.confidence score CACHE ROOT OUT [--digest SHA256]

CACHE is one layout. Save the printed fit digest outside OUT before scoring.
fit consumes the training panel, input-only exterior features, and each
seed's standardized development errors. It never uses evaluation labels.
score reads errors in physical units from the independent raw receipts.
The frozen forecast here is a ball around that seed's Resolve prediction
in the 100-site RMS norm. The ordinary forecast seal fixes its center.

Local dispersion is a proxy, not an identifiability theorem. It can reflect
variation along a steep but deterministic response. Conformal validity
requires an independently fixed model and exchangeable calibration and
future units. Reusing validation for selection or tuning can bias coverage.
There is no conditional, temporal, or post-rejection coverage guarantee.
"""
from __future__ import annotations

import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import pickle
import re
from zipfile import ZipFile
import numpy as np

from . import panels
from .audit import _check, _encode, _groups, _npz, _read, _sha, _unique
from .audit import _forecast as _read_forecast

SEEDS = (17, 41, 61, 83, 107, 131, 151, 181)
K = 16
NOTES = [
    "Radii apply to center RMSE. Width means twice the radius, not pixelwise intervals.",
    "Train-only RMS sample dispersion of 16 nearest center fields by exterior RMS, "
    "including distance ties. Floor is 1e-6 in standardized units.",
    "Calibration uses each object's error/dispersion or unscaled error for the constant control.",
    "Annual calibration uses maxima of monthly scores. Annual success requires all 12 months.",
    "The 90% rule uses rank ceil(0.9*(n+1)). A null multiplier or radius denotes infinity. "
    "With eight calibration years its interval is vacuous. The distinct finite sensitivity "
    "analysis uses rank n, with reference level n/(n+1), never rounded up to 90%.",
    "Selective risk is mean per-object RMSE at fixed retention. Equal-score ties are "
    "fractionally retained. Random rejection has expected risk equal to the full mean.",
    "All reported error correlations use ambiguity scores before conformal scaling. "
    "Constant inputs have undefined correlations (null). Seeds share observations.",
    "Validation-dependent model selection can bias calibration. Temporal dependence, "
    "covariate shift and conditioning on a specific object or retained subset preclude "
    "claims of guaranteed coverage. This is a diagnostic, not a proof of non-identifiability."
]


def dispersion(x, y, query):
    """RMS sample SD within the exterior neighborhood. Ties get equal weight."""
    x, y, query = [np.asarray(a, dtype=float) for a in (x, y, query)]
    _check(x.ndim == y.ndim == query.ndim == 2 and len(x) == len(y) >= 2 and
           x.shape[1] == query.shape[1] and min(x.shape[1], y.shape[1]) > 0 and
           all(np.isfinite(a).all() for a in (x, y, query)), "invalid dispersion inputs")
    k = min(K, len(x))
    scores = np.empty(len(query))
    for i, q in enumerate(query):
        d = np.square(x-q).mean(axis=1)
        near = y[d <= np.partition(d, k-1)[k-1]]
        scores[i] = np.sqrt(near.var(axis=0, ddof=1).mean())
    return np.maximum(scores, 1.e-6)


def _blocks(task, group):
    if task not in panels.CLIMATE:
        return np.arange(len(group))[:, None]
    dates = {}
    for i, g in enumerate(group):
        match = re.fullmatch(task + r"-(\d{4})-(0[1-9]|1[0-2])", g)
        _check(match, "invalid monthly id")
        dates.setdefault(match[1], {})[int(match[2])] = i
    _check(all(len(months) == 12 for months in dates.values()), "incomplete climate year")
    return np.array([[months[m] for m in range(1, 13)] for _, months in sorted(dates.items())])


def calibrate(errors, scale, blocks):
    """One object, or a full year, counts once. None is the +infinity atom."""
    values = np.max((errors/scale)[blocks], axis=1)
    _check(np.isfinite(values).all() and (values >= 0).all(), "invalid calibration values")
    n = len(values)
    rank = (9*(n+1)+9)//10
    def row(name, k, level):
        q = None if k > n else float(np.sort(values)[k-1])
        return dict(rule=name, level=level, units=n, rank=k, multiplier=q)
    rows = [row("nominal90", rank, .9)]
    if rank > n:
        rows.append(row("finite_sensitivity", n, n/(n+1)))
    return rows


def _panels(cache, task, pins):
    seen, xs, groups, replay = set(), [], [], {}
    for part in ("train", "val", "test"):
        name = f"{task}.{part}.npz"
        fields = {"x", "group"}
        if part != "test":
            fields.add("y")
        if part == "train":
            fields.update(("mean", "scale"))
        pins[name], z = _npz(cache/name, fields)
        gs = _groups(z["group"], name)
        _check(seen.isdisjoint(gs), "overlapping partitions")
        seen.update(gs)
        x = z["x"]
        _check(x.shape == (len(gs), 3, 20, 20) and np.isfinite(x).all(), "bad public features")
        if part == "train":
            mask = x[0, 1].astype(bool)
            layout = "dense" if np.array_equal(mask, panels.sensor("dense")) else "sparse"
            _check(np.array_equal(mask, panels.sensor(layout)), "unknown observation layout")
            unit = float(z["scale"])
            y = z["y"]
            _check(unit > 0 and np.isfinite(unit) and y.shape == (len(gs), 100), "bad training panel")
            replay["mean"] = z["mean"][panels.CORE]
        elif part == "val":
            _check(z["y"].shape == (len(gs), 100) and np.isfinite(z["y"]).all(), "bad validation panel")
            replay["y"] = z["y"]
        replay[part] = x
        _check((x[:, 1:] == mask).all() and not x[:, 0, ~mask].any(), "inconsistent observations")
        xs.append(x[:, 0, mask])
        groups.append(gs)
    train, val, public = xs
    return dict(layout=layout, unit=unit, val_group=groups[1], group=groups[2],
                val_score=dispersion(train, y, val).tolist(),
                score=dispersion(train, y, public).tolist()), replay


def _errors(values, n):
    a = np.asarray(values, dtype=float)
    _check(a.shape == (n,) and np.isfinite(a).all() and (a >= 0).all(), "invalid errors")
    return a


def _estimate(raw):
    """Deserialize only this repository's Resolve Estimate, including on torch 2.1."""
    from collections import OrderedDict
    import torch
    from .response import Estimate
    with ZipFile(BytesIO(raw)) as f:
        _check(not any(name.endswith("constants.pkl") for name in f.namelist()), "unexpected TorchScript")
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals([Estimate]):
            m = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    else:
        # Older PyTorch lacks safe_globals for allowlisting a dataclass.
        allowed = {(Estimate.__module__, Estimate.__name__): Estimate,
                   ("collections", "OrderedDict"): OrderedDict,
                   ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2}
        class Restricted:
            class Unpickler(pickle.Unpickler):
                def find_class(self, module, name):
                    _check((module, name) in allowed, "unexpected weight class")
                    return allowed[module, name]
        m = torch.load(BytesIO(raw), map_location="cpu", pickle_module=Restricted, weights_only=False)
    _check(type(m) is Estimate, "wrong model type")
    return m


def _replay(task, seed, rec, errors, data, root, pins, panels_x, evidence):
    """Formal runner labels its forecast with the public input pin, even in dev/.

    The forecast metadata excludes the dev error vector. Validate both outputs
    with the very same checkpoint and the exact panel ordering before calibration.
    """
    import torch
    from .classical import _layout, _observed
    stem = f"{task}.Resolve.{seed}"
    name = stem+".npz"
    h, (meta, pred) = _read_forecast(root/"forecast"/name, (task, "Resolve", seed),
                                    pins[task+".test.npz"], len(data["group"]), 0)
    _check(_encode(dict(meta, errors=rec["errors"])) == _encode(rec), "forecast metadata mismatch")
    raw = _read(root/"weights"/(stem+".pt"))
    m = _estimate(raw)
    x = {k: torch.as_tensor(v, dtype=torch.float32) for k,v in panels_x.items() if k != "mean"}
    ids, _ = _layout(x["train"])
    _check(m.params == meta["params"] and torch.equal(m.ids, ids)
           and torch.allclose(m.avg, _observed(x["train"], ids).mean(0, True), rtol=1.e-9, atol=1.e-12),
           "training inputs disagree with saved Resolve model")
    with torch.no_grad():
        val = (m.predict(x["val"])-x["y"]).square().mean(1).sqrt().numpy()
        replay = m.predict(x["test"]).numpy()*data["unit"]+panels_x["mean"]
    # FP32 output rounding and CPU/GPU reduction order. Compare center fields
    # in training-scale units with two physical FP32 ulps for a large mean.
    tol = 2.e-6*data["unit"]+2*np.abs(np.spacing(pred.astype("f4")))
    _check((np.abs(replay.astype(float)-pred) <= tol).all(), "public forecast replay mismatch")
    _check(np.allclose(val, errors, rtol=1.e-5, atol=2.e-6), "validation error replay mismatch")
    evidence["forecast"][name] = h
    evidence["weights"][stem+".pt"] = _sha(raw)


def _forecast(task, data, root, dev, pins, replay, evidence):
    units = _blocks(task, data["val_group"])
    _blocks(task, data["group"])
    data["unit_type"] = "calendar_year" if task in panels.CLIMATE else "object"
    vals = np.array(data["val_score"])
    forecast = []
    for seed in SEEDS:
        key = f"{task}.Resolve.{seed}.json"
        raw = _read(root/"dev"/key)
        dev[key] = _sha(raw)
        rec = json.loads(raw, object_pairs_hook=_unique)
        errors = _errors(rec["errors"], len(vals))
        if rec.get("panel") == pins[f"{task}.test.npz"]:
            _replay(task, seed, rec, errors, data, root, pins, replay, evidence)
        else:
            metadata = dict(task=task, seed=seed, arm="Resolve", panel=pins[f"{task}.val.npz"])
            _check(all(rec.get(k, v) == v for k, v in metadata.items()), "wrong development receipt")
        for method in ("local", "constant"):
            local = method == "local"
            scale = vals if local else np.ones_like(vals)
            target = np.array(data["score"]) if local else np.ones(len(data["score"]))
            for rule in calibrate(errors, scale, units):
                q = rule["multiplier"]
                radius = None if q is None else (q*data["unit"]*target).tolist()
                forecast.append(dict(seed=seed, method=method, radius=radius, **rule))
    data["forecasts"] = forecast


def fit(cache, root, out, tasks=None):
    cache, root, out = map(Path, (cache, root, out))
    tasks = tasks or [t for t in panels.TASKS if (cache/f"{t}.train.npz").exists()]
    _check(tasks and len(set(tasks)) == len(tasks) and set(tasks) <= set(panels.TASKS), "bad tasks")
    pins, dev, results, evidence = {}, {}, {}, dict(forecast={}, weights={})
    for task in tasks:
        results[task], replay = _panels(cache, task, pins)
        _forecast(task, results[task], root, dev, pins, replay, evidence)
    _check(len({r["layout"] for r in results.values()}) == 1, "mixed layouts")
    if (root/"seal.json").exists():
        _check_seal(json.loads(_read(root/"seal.json"), object_pairs_hook=_unique), pins, evidence)
    frozen = _encode(dict(version=2, arm="Resolve", seeds=SEEDS, k=K, notes=NOTES, cache=pins,
                          replay=evidence,
                          dev=dev, panels=results, code_sha256=panels.digest(Path(__file__))))
    out.mkdir(parents=True, exist_ok=True)
    path = out/"frozen.json"
    if path.exists():
        _check(_read(path) == frozen, "different confidence forecast already frozen")
    else:
        with path.open("xb") as f:
            f.write(frozen)
    return _sha(frozen)


def _ranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts)-.5*counts)[inverse]


def _corr(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def selective(scores, errors):
    """A fixed number accepted, averaging uniformly over cutoff ties."""
    risks = []
    n = len(scores)
    for pct in range(100, 0, -10):
        keep = (n*pct+99)//100
        threshold = np.sort(scores)[keep-1]
        tied = scores == threshold
        certain = scores < threshold
        risk = (errors[certain].sum()+errors[tied].mean()*(keep-certain.sum()))/keep
        risks.append(dict(target_pct=pct, accepted=keep, rejected_fraction=1.-keep/n,
                          rmse=float(risk), random_rmse=float(errors.mean())))
    return risks


def _evaluate(task, panel, root, receipts, pins, objects, summary, curves):
    g = panel["group"]
    scores = np.array(panel["score"])
    blocks = _blocks(task, g)
    for seed in SEEDS:
        name = f"raw/{task}.Resolve.{seed}.npz"
        pins[name], packet = _npz(root/name, ("errors", "group", "delta"))
        if receipts is not None:
            _check(receipts.get(name) == pins[name], "raw score receipt mismatch")
        _check(_groups(packet["group"], name) == g, "group order mismatch")
        errors = _errors(packet["errors"], len(g))
        key = dict(task=task, layout=panel["layout"], seed=seed)
        correlations = dict(pearson=_corr(scores, errors),
                            spearman=_corr(_ranks(scores), _ranks(errors)))
        curves.extend(dict(key, **r) for r in selective(scores, errors))
        for forecast in panel["forecasts"]:
            if forecast["seed"] != seed:
                continue
            meta = {**key, **{k: v for k, v in forecast.items() if k != "radius"}}
            radius = forecast["radius"]
            finite = radius is not None
            if finite:
                radius = _errors(radius, len(g))
            else:
                radius = np.full(len(g), np.inf)
            hit = errors <= radius
            mean = float(radius.mean()) if finite else None
            row = dict(meta, **correlations, finite=finite, mean_radius=mean,
                       mean_width=None if mean is None else 2*mean,
                       mean_rmse=float(errors.mean()), object_coverage=float(hit.mean()),
                       unit_type=panel["unit_type"], evaluation_units=len(blocks),
                       coverage=float(hit[blocks].all(axis=1).mean()))
            summary.append(row)
            for i, group in enumerate(g):
                objects.append(dict(meta, group=group, score=float(scores[i]),
                                    rmse=float(errors[i]), radius=float(radius[i]) if finite else None,
                                    covered=bool(hit[i])))


def _check_seal(provenance, pins, evidence):
    _check(all(provenance["cache"].get(k) == h for k, h in pins.items()),
           "score based on different cache")
    _check(all(provenance["forecasts"].get(k) == h for k, h in evidence["forecast"].items()),
           "sealed forecast differs from replay")


def score(cache, root, out, digest=None):
    cache, root, out = map(Path, (cache, root, out))
    frozen = _read(out/"frozen.json")
    if digest is not None:
        _check(_sha(frozen) == digest, "confidence digest mismatch")
    stamp = json.loads(frozen, object_pairs_hook=_unique)
    _check(stamp["seeds"] == list(SEEDS) and stamp["arm"] == "Resolve"
           and set(stamp["panels"]) <= set(panels.TASKS)
           and stamp["code_sha256"] == panels.digest(Path(__file__)), "different protocol")
    for folder, mapping in ((cache, stamp["cache"]), (root/"dev", stamp["dev"]),
                            (root/"forecast", stamp["replay"]["forecast"]),
                            (root/"weights", stamp["replay"]["weights"])):
        for name, pin in mapping.items():
            _check(Path(name).name == name and _sha(_read(folder/name)) == pin, "input pin mismatch")
    receipts = None
    if (root/"scored.json").exists():
        report = json.loads(_read(root/"scored.json"), object_pairs_hook=_unique)
        seal = _read(root/"seal.json")
        _check(report["seal"] == _sha(seal), "score seal mismatch")
        provenance = json.loads(seal, object_pairs_hook=_unique)
        _check_seal(provenance, stamp["cache"], stamp["replay"])
        receipts = report["receipts"]
    pins, objects, summary, curves = {}, [], [], []
    for task, panel in stamp["panels"].items():
        _evaluate(task, panel, root, receipts, pins, objects, summary, curves)
    tables = dict(objects=objects, summary=summary, selective=curves)
    payload = dict(frozen_sha256=_sha(frozen), digest_checked=digest is not None,
                   audit_checked=receipts is not None, raw_sha256=pins, notes=NOTES, **tables)
    raw = _encode(payload)
    for key, rows in tables.items():
        with (out/(key+".csv")).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out/"confidence.json").write_bytes(raw)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("fit", "score"):
        p = modes.add_parser(name)
        for key in ("cache", "root", "out"):
            p.add_argument(key, type=Path)
        if name == "fit":
            p.add_argument("--tasks", nargs="+", choices=panels.TASKS)
        else:
            p.add_argument("--digest")
    args = vars(parser.parse_args())
    if args.pop("mode") == "fit":
        print(fit(**args))
    else:
        result = score(**args)
        print(result["frozen_sha256"], "summary rows", len(result["summary"]))
