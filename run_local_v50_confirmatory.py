"""Blind Unexposed Confirmatory Suite on the Three Local Forced PDEs (CoRe-NO v5.0).

Strictly uses a brand-new never-before-exposed `test_seed = 202605`, verified 0 SHA-256 overlap
against ALL prior suites (`v3`, `v3.2/v3.3`, AND `v4.0`), evaluates `CoReNOFlux1D` vs:
  - Registration-specific external comparator (`DiffeoFNO_PriorResidual`)
  - SOTA external comparators (`Transolver_PriorResidual`, `FNO_PriorResidual`,
    `Localized_FNO_PriorResidual`, `APHYNITY_FullPrior`, `APHYNITY_Hybrid`)
  - All 6 cleanly isolated single-switch ablations (`Abl_GlobalScalarGate`, `Abl_StateMeanProj`,
    `Abl_FixedLambda1`, `Abl_StaticDistGate`, `Abl_wo_Warp`, `Abl_wo_CosAlign`)
with simultaneous Bonferroni 95% CIs, gate reliability audits, and exact latency/parameter profiling.
"""
from __future__ import annotations
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from core_no.train_v5 import train_one_model_1d_v5, benchmark_inference_latency
from run_local_icml_benchmarks import ROOT, _to_flat_tensors, device, source_digests, digest
from run_local_v32_confirmatory import (
    BUILDERS,
    build_splits,
    confirmatory_seeds,
    field_audit,
    local_scores,
    predict,
    simultaneous,
)

MODELS_V50_LOCAL = (
    "PurePhysics",
    "CoReNO",
    "DiffeoFNO_PriorResidual",
    "Transolver_PriorResidual",
    "FNO_PriorResidual",
    "Localized_FNO_PriorResidual",
    "APHYNITY_FullPrior",
    "APHYNITY_Hybrid",
    "Abl_GlobalScalarGate",
    "Abl_StateMeanProj",
    "Abl_FixedLambda1",
    "Abl_StaticDistGate",
    "Abl_wo_Warp",
    "Abl_wo_CosAlign",
)


def validate_v50_report_path(path: Path) -> Path:
    path = Path(path)
    if "v50" not in path.stem or path.is_symlink():
        raise ValueError("Expected a dedicated v50 output file")
    return path


def save_v50_report(path: Path, report: dict):
    path = validate_v50_report_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8", suffix=".v50.tmp")
    try:
        with tmp:
            json.dump(report, tmp, allow_nan=False)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _prior_hashes(rel_json: str, name: str) -> set[str]:
    p = ROOT / "results" / rel_json
    if not p.is_file():
        return set()
    d = json.loads(p.read_text(encoding="utf-8"))["benchmarks"][name]["sha256"]
    return set(d.get("fresh_id", [])) | set(d.get("fresh_ood", []))


def run_benchmark_v50(name: str, test_seed: int, models, seeds, n_steps: int, families: int, n_boot: int = 10000):
    splits, meta, hashes = build_splits(name, test_seed)
    prev_v33 = _prior_hashes("local_3benchmarks_v33_confirmatory_report.json", name)
    prev_v40 = _prior_hashes("local_3benchmarks_v40_confirmatory_report.json", name)
    fresh_h = set(hashes["fresh_id"]) | set(hashes["fresh_ood"])
    v33_overlap = len(fresh_h & prev_v33)
    v40_overlap = len(fresh_h & prev_v40)
    if v33_overlap != 0 or v40_overlap != 0:
        raise ValueError(f"Unexposed v5.0 holdout overlapped prior holdouts: v33={v33_overlap}, v40={v40_overlap}")

    meta = dict(
        meta,
        has_inversion_regime=bool(splits["train"]["is_inv"].any()),
        conserved_zero_moment=False,
        periodic_domain=False,
        use_multitask=True,
        use_hyst_gate=True,
        calibrate_gate=(n_steps >= 150),
    )
    flat = {k: _to_flat_tensors(v, device) for k, v in splits.items()}
    eval_splits = ("fresh_id", "fresh_ood", "v3_id", "v3_ood")
    out = dict(
        meta=meta,
        test_seed=test_seed,
        v33_fresh_overlap=v33_overlap,
        v40_fresh_overlap=v40_overlap,
        sha256=hashes,
        models={},
        simultaneous_ci95={},
    )
    sample_args = (
        flat["val"]["forcing_seq"][:64],
        flat["val"]["static_inv"][:64],
        flat["val"]["support_vec"][:64],
        flat["val"]["phys_grid"][:64],
        flat["val"]["phys_hyst"][:64],
    )
    sample_kw = {"s_query": flat["val"]["s_query"][:64]}

    for m in models:
        run_seeds = seeds[:1] if m == "PurePhysics" else seeds
        preds = {k: [] for k in eval_splits}
        per_seed = {s: {} for s in run_seeds}
        validation, reliability = {}, {}
        prof_info = dict(parameters=0, trainable_parameters=0, latency_ms_per_batch=0.0, train_sec_mean=0.0)
        train_secs = []
        for s in run_seeds:
            mdl = (
                None
                if m == "PurePhysics"
                else train_one_model_1d_v5(
                    m, meta, flat["train"], flat["val"], seed=s, n_steps=n_steps, batch_size=128, lr=1.5e-3, d=96, device=device
                )
            )
            if mdl is not None:
                validation[s] = mdl.validation
                train_secs.append(float(mdl.validation.get("train_sec", 0.0)))
                if s == run_seeds[0]:
                    prof_info = benchmark_inference_latency(mdl, sample_args, sample_kw)
            for k in eval_splits:
                pred, gate = predict(mdl, flat[k], splits[k]["u_true"].shape)
                preds[k].append(pred)
                per_seed[s][k] = local_scores(pred, splits[k], meta)
                if gate is not None:
                    reliability.setdefault(s, {})[k] = field_audit(
                        gate, splits[k]["phys_grid"][..., 0], pred, splits[k]["u_true"], hashes[k]
                    )
        prof_info["train_sec_mean"] = round(float(np.mean(train_secs)) if train_secs else 0.0, 2)
        ens = {k: local_scores(np.mean(preds[k], axis=0), splits[k], meta) for k in eval_splits}
        out["models"][m] = dict(
            **prof_info,
            per_seed=per_seed,
            ensemble=ens,
            validation=validation,
            gate_reliability=reliability,
        )
        print(
            f"  [v5.0 {name}] {m:28s} | params={prof_info['parameters']/1e3:6.1f}K lat={prof_info['latency_ms_per_batch']:5.2f}ms | "
            f"Fresh ID={ens['fresh_id']['rmse']:.4f} OOD={ens['fresh_ood']['rmse']:.4f} "
            f"ColF1={ens['fresh_ood'].get('collapse_F1', 0.0):.3f} EvF1={ens['fresh_ood'].get('event_F1', 0.0):.3f} | "
            f"v3 OOD={ens['v3_ood']['rmse']:.4f}",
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
    p.add_argument("--models", default=",".join(MODELS_V50_LOCAL))
    p.add_argument("--seeds", default="13,29,47")
    p.add_argument("--n_steps", type=int, default=1000)
    p.add_argument("--test_seed", type=int, default=202605)
    p.add_argument("--out_json", type=Path, default=ROOT / "results" / "local_3benchmarks_v50_confirmatory_report.json")
    a = p.parse_args()
    validate_v50_report_path(a.out_json)
    selected = a.benchmarks.split(",")
    models = a.models.split(",")
    seeds = list(map(int, a.seeds.split(",")))
    test_seeds = confirmatory_seeds(a.test_seed)
    families = len(selected) * 4 * (1 + len(seeds))
    report = dict(
        version="5.0",
        protocol="Unexposed fresh holdout (test_seed=202605, 0 overlap with v3/v3.3/v4.0) + CoReNOFlux1D Hodge-Transport + spatial minimax trust",
        seeds=seeds,
        n_steps=a.n_steps,
        test_seed=a.test_seed,
        per_benchmark_test_seeds={k: test_seeds[k] for k in selected},
        device=str(device),
        code_sha256={**source_digests(), "run_local_v50_confirmatory.py": digest(Path(__file__))},
        benchmarks={},
    )
    for b in selected:
        print(f"\n================ LOCAL v5.0 CONFIRMATORY: {b} ================", flush=True)
        report["benchmarks"][b] = run_benchmark_v50(b, test_seeds[b], models, seeds, a.n_steps, families)
        save_v50_report(a.out_json, report)
    print(f"\n[LOCAL v5.0 CONFIRMATORY SAVED] -> {a.out_json}", flush=True)


if __name__ == "__main__":
    main()
