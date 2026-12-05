"""Blind unexposed system-level attribution on the three local PDEs (CoRe-NO v4.0).

Uses a brand-new unexposed `test_seed = 202604` strictly disjoint (0 SHA-256 overlap)
from BOTH archived v3 (`test_seed=None`) AND v3.2/v3.3 (`test_seed=902026`), adds
`Transolver_PriorResidual` (ICML 2024 Physics-Attention), and enables training-fold
excess-variance Epinet calibration (`use_var_floor_grid=True`).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from run_local_icml_benchmarks import ROOT, _to_flat_tensors, device, train_one_model, source_digests, digest
from run_local_v32_confirmatory import (
    BUILDERS,
    INPUTS,
    build_splits,
    confirmatory_seeds,
    field_audit,
    local_scores,
    predict,
    simultaneous,
)

MODELS_V40 = (
    "PurePhysics",
    "CoReNO",
    "Transolver_PriorResidual",
    "Localized_FNO_PriorResidual",
    "FNO_PriorResidual",
    "APHYNITY_Hybrid",
    "APHYNITY_FullPrior",
    "Abl_StaticDistGate",
    "Abl_FixedLambda1",
    "Abl_wo_Action",
    "Abl_wo_Warp",
    "Abl_wo_OrthoProj",
)


def validate_v40_report_path(path):
    path = Path(path)
    if "v40" not in path.stem or path.is_symlink():
        raise ValueError("Expected a dedicated v40 output file")
    return path


def save_v40_report(path, report):
    path = validate_v40_report_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8", suffix=".v40.tmp")
    try:
        with tmp:
            json.dump(report, tmp, allow_nan=False)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def prior_v33_hashes(name: str) -> set[str]:
    p = ROOT / "results" / "local_3benchmarks_v33_confirmatory_report.json"
    if not p.is_file():
        return set()
    d = json.loads(p.read_text(encoding="utf-8"))["benchmarks"][name]["sha256"]
    return set(d.get("fresh_id", [])) | set(d.get("fresh_ood", []))


def run_benchmark_v40(name, test_seed, models, seeds, n_steps, families, n_boot=10000):
    splits, meta, hashes = build_splits(name, test_seed)
    prev_h = prior_v33_hashes(name)
    fresh_h = set(hashes["fresh_id"]) | set(hashes["fresh_ood"])
    v33_overlap = len(fresh_h & prev_h)
    if v33_overlap != 0:
        raise ValueError(f"Unexposed v4.0 fresh holdout overlapped v3.2/v3.3 holdout ({v33_overlap})!")
    meta = dict(
        meta,
        has_inversion_regime=bool(splits["train"]["is_inv"].any()),
        conserved_zero_moment=False,
        calibrate_gate=n_steps >= 150,
        use_var_floor_grid=True,
    )
    flat = {k: _to_flat_tensors(v, device) for k, v in splits.items()}
    eval_splits = ("fresh_id", "fresh_ood", "v3_id", "v3_ood")
    out = dict(
        meta=meta,
        test_seed=test_seed,
        v33_fresh_overlap=v33_overlap,
        sha256=hashes,
        models={},
        simultaneous_ci95={},
    )
    for m in models:
        run_seeds = seeds[:1] if m == "PurePhysics" else seeds
        preds = {k: [] for k in eval_splits}
        per_seed = {s: {} for s in run_seeds}
        validation, reliability = {}, {}
        n_params = 0
        for s in run_seeds:
            mdl = None if m == "PurePhysics" else train_one_model(m, meta, flat["train"], flat["val"], seed=s, n_steps=n_steps)
            if mdl is not None:
                n_params = int(sum(p.numel() for p in mdl.parameters()))
                validation[s] = mdl.validation
            for k in eval_splits:
                pred, gate = predict(mdl, flat[k], splits[k]["u_true"].shape)
                preds[k].append(pred)
                per_seed[s][k] = local_scores(pred, splits[k], meta)
                if gate is not None:
                    reliability.setdefault(s, {})[k] = field_audit(
                        gate, splits[k]["phys_grid"][..., 0], pred, splits[k]["u_true"], hashes[k]
                    )
        ens = {k: local_scores(np.mean(preds[k], axis=0), splits[k], meta) for k in eval_splits}
        out["models"][m] = dict(
            parameters=n_params,
            per_seed=per_seed,
            ensemble=ens,
            validation=validation,
            gate_reliability=reliability,
        )
        print(
            f"  [v4.0 {name}] {m:28s} | params={n_params/1e3:6.1f}K | "
            f"Fresh ID={ens['fresh_id']['rmse']:.4f} OOD={ens['fresh_ood']['rmse']:.4f} "
            f"ColF1={ens['fresh_ood'].get('collapse_F1', 0.0):.3f} | v3 OOD={ens['v3_ood']['rmse']:.4f}",
            flush=True,
        )
    for k in eval_splits:
        out["simultaneous_ci95"][k] = {
            "ensemble": simultaneous({m: out["models"][m]["ensemble"][k] for m in models}, n_boot, families),
            **{
                s: simultaneous(
                    {m: out["models"][m]["per_seed"][seeds[0] if m == "PurePhysics" else s][k] for m in models},
                    n_boot,
                    families,
                )
                for s in seeds
            },
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmarks", default=",".join(BUILDERS))
    p.add_argument("--models", default=",".join(MODELS_V40))
    p.add_argument("--seeds", default="13,29,47")
    p.add_argument("--n_steps", type=int, default=1000)
    p.add_argument("--test_seed", type=int, default=202604)
    p.add_argument("--out_json", type=Path, default=ROOT / "results" / "local_3benchmarks_v40_confirmatory_report.json")
    a = p.parse_args()
    validate_v40_report_path(a.out_json)
    selected = a.benchmarks.split(",")
    models = a.models.split(",")
    seeds = list(map(int, a.seeds.split(",")))
    test_seeds = confirmatory_seeds(a.test_seed)
    families = len(selected) * 4 * (1 + len(seeds))
    report = dict(
        version="4.0",
        status="in_progress",
        test_seed=a.test_seed,
        seeds=seeds,
        n_steps=a.n_steps,
        unexposed_blind=True,
        source_sha256={**source_digests(), Path(__file__).name: digest(__file__)},
        bonferroni_families=families,
        bootstrap_unit="paired system",
        contrast="CoReNO minus comparator",
        benchmarks={},
    )
    for name in selected:
        report["benchmarks"][name] = run_benchmark_v40(name, test_seeds[name], models, seeds, a.n_steps, families)
        save_v40_report(a.out_json, report)
    report["status"] = "complete"
    save_v40_report(a.out_json, report)
    print(f"[OK] Saved complete v4.0 Local report -> {a.out_json}", flush=True)


if __name__ == "__main__":
    main()
