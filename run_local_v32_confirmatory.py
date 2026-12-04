"""Blind system-level attribution on the three local PDEs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import (build_benchmark1_convdiff, build_benchmark2_stefan, build_benchmark3_burgers,
                        evaluate_pde_predictions)
from core_no import audit_gate_reliability, interp_1d_uniform
from run_local_icml_benchmarks import ROOT, _to_flat_tensors, device, train_one_model, source_digests, digest

MODELS = ("PurePhysics", "CoReNO", "Localized_FNO_PriorResidual", "FNO_PriorResidual", "APHYNITY_Hybrid",
          "APHYNITY_FullPrior", "Abl_StaticDistGate", "Abl_FixedLambda1", "Abl_wo_Action",
          "Abl_wo_Warp", "Abl_wo_OrthoProj")
BUILDERS = {"Bench1_ForcedConvDiff": build_benchmark1_convdiff, "Bench2_TwoPhaseStefan": build_benchmark2_stefan,
            "Bench3_ForcedBurgers": build_benchmark3_burgers}
INPUTS = ("forcing_seq", "static_inv", "support_vec", "phys_grid", "phys_hyst")


def validate_report_path(path):
    path = Path(path)
    if not any(tok in path.stem for tok in ("v32", "v33")) or "nested_v3" in {part.casefold() for part in path.resolve().parts} or path.is_symlink():
        raise ValueError("Expected a dedicated v32/v33 output file")
    return path


def save_report(path, report):
    path = validate_report_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8", suffix=".v32.tmp")
    try:
        with tmp:
            json.dump(report, tmp, allow_nan=False)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def system_audit(splits):
    hashes = {}
    seen = set()
    for name, data in splits.items():
        ids = [hashlib.sha256(st[0].tobytes() + forcing.tobytes()).hexdigest()
               for st, forcing in zip(data["static_inv"], data["forcing_seq"])]
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"System overlap in {name}")
        hashes[name] = ids
        seen.update(ids)
    return hashes


def confirmatory_seeds(test_seed=902026):
    """Independent deterministic system streams per PDE, distinct from both smoke streams."""
    streams = np.random.SeedSequence(test_seed).spawn(len(BUILDERS))
    return {name:int(stream.generate_state(1)[0]) for name,stream in zip(BUILDERS,streams)}


def build_splits(name, test_seed):
    fresh = BUILDERS[name](device=device, test_seed=test_seed)
    cache = ROOT/"cache"/"v3"/(name+".pt")
    if not cache.is_file():
        cache = ROOT/"cache"/(name+".pt")
    archive = ROOT/"results"/"local_3benchmarks_v31_report.json"
    if cache.is_file() and archive.is_file():
        expected = json.loads(archive.read_text())["benchmarks"][name]["meta"]["data_sha256"]
        if digest(cache)!=expected:
            raise ValueError(f"Historical cache checksum mismatch for {name}")
    historical = (torch.load(cache, map_location="cpu", weights_only=False) if cache.is_file()
                  else BUILDERS[name](device=device))
    # Regenerated train/val sparse queries use the same stable CRC32 seeds as the v3 trainer.
    for key in ("train","val"):
        for field in (*INPUTS, "u_true"):
            if not np.array_equal(fresh[key][field], historical[key][field]):
                raise ValueError(f"Historical {key}/{field} differs from regenerated benchmark")
    splits = dict(train=fresh["train"], val=fresh["val"], fresh_id=fresh["test_id"], fresh_ood=fresh["test_ood"],
                  v3_id=historical["test_id"], v3_ood=historical["test_ood"])
    # Stefan's builder also reports label-derived energy budgets for each split.
    # Only fixed task settings enter the trainer.
    meta = {k:v for k,v in fresh["meta"].items() if k!="native_enthalpy_budget"}
    return splits, meta, system_audit(splits)


@torch.no_grad()
def predict(model, flat, shape, *, coords=None, coarse_interp_only=False, fine_ic=None, batch=128):
    """Evaluate using only forward inputs. Return all gate observations in sample order."""
    outputs, lambdas, distances = [], [], []
    for start in range(0, len(flat["static_inv"]), batch):
        sl = slice(start, start+batch)
        inputs = [flat[k][sl] for k in INPUTS]
        q = None if coords is None else coords.expand(len(inputs[0]), -1)
        if model is None:
            pred = inputs[3][...,0]
            if q is not None:
                pred = interp_1d_uniform(pred, q)
        else:
            kwargs = {"coarse_interp_only":True} if coarse_interp_only else {}
            if fine_ic is not None:
                kwargs["u0_fine"] = fine_ic[sl]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type=="cuda"):
                out = model(*inputs, s_query=q, **kwargs)
            pred = out["u_grid" if q is None else "u_query"]
            if "lambda_sup" in out:
                lambdas.append(out["lambda_sup"].float().cpu().numpy())
                distances.append(model.support_gate.mahalanobis_sq(inputs[2]).flatten().cpu().numpy())
        outputs.append(pred.float().cpu().numpy())
    gate = (np.concatenate(lambdas), np.concatenate(distances)) if lambdas else None
    return np.concatenate(outputs).reshape(shape), gate


def field_audit(gate, prior, pred, truth, ids):
    def rmse(x):
        return np.sqrt(np.mean((x.astype("f8")-truth)**2, axis=-1)).ravel()
    return audit_gate_reliability(gate[0], rmse(prior), rmse(pred), gate[1], np.repeat(ids, truth.shape[1]))


def local_scores(pred, data, meta):
    metrics, errors = evaluate_pde_predictions(pred, data["u_true"], meta["osc_collapse_thr"], meta["osc_struct_thr"],
                                               meta["inv_check"], stefan=meta["name"].startswith("Bench2"),
                                               return_system_counts=True)
    # Shape metrics are undefined when a split has no structured profiles.
    metrics = {k:None if isinstance(v,float) and not np.isfinite(v) else v for k,v in metrics.items()}
    return dict(metrics, system_rmse=errors.tolist())


def simultaneous(scores, n_boot=10000, families=1):
    """One paired trajectory draw for all models and all four endpoints within a split."""
    names = list(scores)
    errors = np.array([scores[m]["system_rmse"] for m in names]).T
    counts = [np.array([scores[m]["system_counts"][k] for m in names]).transpose(1,0,2) for k in ("collapse","event")]
    n = len(errors)
    k = max(1, int(np.ceil(.1*n)))

    def estimate(ix):
        sample = errors[ix]
        fields = [sample.mean(1), np.partition(sample, n-k, axis=1)[:,-k:].mean(1)]
        for events in counts:
            tp, fp, fn = np.moveaxis(events[ix].sum(1), -1, 0)
            fields.append(2*tp / np.maximum(2*tp + fp + fn, 1))
        out = np.stack(fields, axis=-1)
        if "CoReNO" in names:
            out = np.concatenate([out, out[:,names.index("CoReNO"),None,:]-out], axis=1)
        return out

    center = estimate(np.arange(n)[None])[0]
    rng = np.random.default_rng(2026)
    draws = np.concatenate([estimate(rng.integers(n, size=(min(128,n_boot-i),n))) for i in range(0,n_boot,128)])
    se = draws.std(0, ddof=1)
    t = np.divide(draws-center, se, out=np.zeros_like(draws), where=se>1e-14)
    critical = float(np.quantile(np.abs(t).max((1,2)), 1-.05/families))
    labels = names + (["CoReNO - "+m for m in names] if "CoReNO" in names else [])
    intervals = {m:{k:dict(estimate=float(v), ci95=[float(v-critical*s),float(v+critical*s)])
                    for k,v,s in zip(("rmse","cvar10_rmse","collapse_F1","event_F1"),row,sd)}
                 for m,row,sd in zip(labels,center,se)}
    return dict(method="paired system bootstrap max-|t|, all model levels and contrasts across four metrics within split",
                n_resamples=n_boot, critical_value=critical, bonferroni_families=families, intervals=intervals)


def run_benchmark(name, test_seed, models, seeds, steps, *, families=1, n_boot=10000):
    data, meta, hashes = build_splits(name, test_seed)
    meta.update(has_inversion_regime=bool(data["train"]["is_inv"].any()))
    flat = {key:_to_flat_tensors(value, device) for key,value in data.items()}
    held = [key for key in data if key not in ("train","val")]
    report = dict(meta=meta, generator_seeds=dict(fresh_id=test_seed,fresh_ood=test_seed+1), sha256=hashes, models={})
    for name in models:
        row = dict(per_seed={}, validation={}, gate_reliability={}, ensemble={})
        sums = {key:np.zeros_like(data[key]["u_true"], dtype="f8") for key in held}
        run_seeds = seeds[:1] if name=="PurePhysics" else seeds
        for seed in run_seeds:
            model = None if name=="PurePhysics" else train_one_model(name, meta, flat["train"], flat["val"], seed, steps)
            if model is not None:
                row["validation"][seed] = model.validation
            row["per_seed"][seed] = {}
            for key in held:
                truth = data[key]["u_true"]
                p, gate = predict(model, flat[key], truth.shape)
                sums[key] += p
                row["per_seed"][seed][key] = local_scores(p, data[key], meta)
                if gate is not None:
                    row["gate_reliability"].setdefault(seed,{})[key] = field_audit(
                        gate, data[key]["phys_grid"][...,0], p, truth, hashes[key])
        for key in held:
            row["ensemble"][key] = local_scores(sums[key]/len(run_seeds), data[key], meta)
        report["models"][name] = row
        print(meta["name"], name, "scored", flush=True)
    intervals = {}
    for key in held:
        intervals[key] = {}
        for tag in [*seeds, "ensemble"]:
            scores = {m:(row["ensemble"][key] if tag=="ensemble" else row["per_seed"][seeds[0] if m=="PurePhysics" else tag][key])
                      for m,row in report["models"].items()}
            intervals[key][tag] = simultaneous(scores,n_boot,families)
    report["simultaneous_ci95"] = intervals
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Bench1 smoke, seed 13, 384 steps, independent fresh test seed 902025")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--benchmarks", help="Comma-separated benchmark names")
    parser.add_argument("--n_steps", type=int)
    parser.add_argument("--out_json", type=Path, help="Optional dedicated v32/v33 output report path")
    args = parser.parse_args()
    names = list(dict.fromkeys(["PurePhysics", *args.models.split(",")]))
    if set(names)-set(MODELS):
        parser.error("Unknown attribution model")
    benches = args.benchmarks.split(",") if args.benchmarks else list(BUILDERS)[:1 if args.quick else None]
    seeds = [13] if args.quick else [13,29,47]
    steps = args.n_steps or (384 if args.quick else 1000)
    test_seed = 902025 if args.quick else 902026
    suffix = "_quick" if args.quick else ""
    path = args.out_json or (ROOT/"results"/f"local_3benchmarks_v32_confirmatory{suffix}_report.json")
    ver = "3.3" if "v33" in path.stem else "3.2"
    report = dict(version=ver, status="in_progress", test_seed=test_seed, seeds=seeds, n_steps=steps,
                  quick=args.quick, source_sha256={**source_digests(),Path(__file__).name:digest(__file__)}, benchmarks={})
    streams = dict.fromkeys(benches,test_seed) if args.quick else confirmatory_seeds(test_seed)
    report["simultaneous_family"] = "All requested tasks, splits, model levels and contrasts, and four metrics, separately per estimator"
    for name in benches:
        report["benchmarks"][name] = run_benchmark(name, streams[name], names, seeds, steps, families=4*len(benches))
        save_report(path, report)
    report["status"] = "complete"
    save_report(path, report)
    print(path, flush=True)


if __name__ == "__main__":
    main()

