"""Run ICML 2024-2025 / ICLR Competitor Baselines on the 3 General PDE Benchmarks:
  - Operator_ProbConserv (Chandra Mouli, Maddix, Stuart, Mahoney, ICML 2024)
  - Localized_FNO        (Liu-Schiaffini et al., ICML 2024)
  - APHYNITY_Hybrid      (Yin et al., ICLR 2021 / minimal-norm imperfect-physics residual)
Compared head-to-head against CoReNO (default 1-Lipschitz RadiusGate beta=0.35) under
100% IDENTICAL cached splits, 3 seeds (13, 29, 47), 1,000 steps, and system-level 10k bootstrap!
"""
from __future__ import annotations
import argparse
import json
from core_no import DEFAULT_GATE, add_gate_arguments, gate_config
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core_no import (
    make_model,
    compute_coreno_loss,
    compute_probconserv_loss,
    compute_aphynity_loss,
)
from benchmarks import (
    build_benchmark1_convdiff,
    build_benchmark2_stefan,
    build_benchmark3_burgers,
    evaluate_pde_predictions,
    paired_bootstrap_systems,
)
from run_local_icml_benchmarks import (
    _to_flat_tensors,
    predict_split_dense,
    _agg_seed_dicts,
    _load_or_build_benchmark,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS_TO_COMPARE = [
    "CoReNO",
    "Operator_ProbConserv",
    "Localized_FNO",
    "APHYNITY_Hybrid",
]


# The local and competitor suites share the optimizer, loss dispatch and gate.
from run_local_icml_benchmarks import train_one_model as train_model_icml


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser()
    add_gate_arguments(parser)
    gate = gate_config(parser.parse_args())
    out = {"gate":gate, "device": str(device), "benchmarks": {}}
    seeds = (13, 29, 47)

    for bname, bfn in [
        ("Bench1_ForcedConvDiff", build_benchmark1_convdiff),
        ("Bench2_TwoPhaseStefan", build_benchmark2_stefan),
        ("Bench3_ForcedBurgers", build_benchmark3_burgers),
    ]:
        print(f"\n=== ICML 2024-2025 COMPETITORS ON {bname} ===", flush=True)
        ds = _load_or_build_benchmark(bname, bfn)
        meta = ds["meta"]
        meta["gate"] = gate
        tr_flat = _to_flat_tensors(ds["train"], device)
        va_flat = _to_flat_tensors(ds["val"], device)
        id_flat = _to_flat_tensors(ds["test_id"], device)
        ood_flat = _to_flat_tensors(ds["test_ood"], device)
        u_id_true = ds["test_id"]["u_true"]
        u_ood_true = ds["test_ood"]["u_true"]
        osc_c, osc_s, inv_c = meta["osc_collapse_thr"], meta["osc_struct_thr"], meta["inv_check"]

        bres = {"models": {}, "bootstrap_vs_CoReNO_ens3": {}, "bootstrap_vs_CoReNO_s13": {}}
        ps_id_e, ps_ood_e, ps_id_s, ps_ood_s = {}, {}, {}, {}

        for mname in MODELS_TO_COMPARE:
            tm = time.time()
            id_preds, ood_preds, id_sm, ood_sm = [], [], [], []
            for s in seeds:
                mdl = train_model_icml(mname, meta, tr_flat, va_flat, seed=s, n_steps=1000)
                p_id = predict_split_dense(mdl, id_flat, u_id_true.shape[:2])
                p_ood = predict_split_dense(mdl, ood_flat, u_ood_true.shape[:2])
                id_preds.append(p_id); ood_preds.append(p_ood)
                mi, psi = evaluate_pde_predictions(p_id, u_id_true, osc_c, osc_s, inv_c, stefan=bname=="Bench2_TwoPhaseStefan")
                mo, pso = evaluate_pde_predictions(p_ood, u_ood_true, osc_c, osc_s, inv_c, stefan=bname=="Bench2_TwoPhaseStefan")
                id_sm.append(mi); ood_sm.append(mo)
                if s == seeds[0]:
                    ps_id_s[mname] = psi; ps_ood_s[mname] = pso
            mi_e, psi_e = evaluate_pde_predictions(np.mean(id_preds, axis=0), u_id_true, osc_c, osc_s, inv_c, stefan=bname=="Bench2_TwoPhaseStefan")
            mo_e, pso_e = evaluate_pde_predictions(np.mean(ood_preds, axis=0), u_ood_true, osc_c, osc_s, inv_c, stefan=bname=="Bench2_TwoPhaseStefan")
            ps_id_e[mname] = psi_e; ps_ood_e[mname] = pso_e
            id_ms = _agg_seed_dicts(id_sm); ood_ms = _agg_seed_dicts(ood_sm)
            bres["models"][mname] = {
                "id_single_mean_std": id_ms, "ood_single_mean_std": ood_ms,
                "id_ens3": mi_e, "ood_ens3": mo_e, "elapsed_sec": round(time.time() - tm, 1),
            }
            print(
                f"  {mname:22s} ({time.time()-tm:4.1f}s) | "
                f"ID 1s={id_ms['rmse']['mean']:.4f}+-{id_ms['rmse']['std']:.4f} ens={mi_e['rmse']:.4f} Front={mi_e['front_mae']:.4f} ColF1={mi_e['collapse_F1']:.3f} | "
                f"OOD 1s={ood_ms['rmse']['mean']:.4f}+-{ood_ms['rmse']['std']:.4f} ens={mo_e['rmse']:.4f} Front={mo_e['front_mae']:.4f} ColF1={mo_e['collapse_F1']:.3f}",
                flush=True,
            )

        for mname in [m for m in MODELS_TO_COMPARE if m != "CoReNO"]:
            bres["bootstrap_vs_CoReNO_ens3"][mname] = {
                "id_rmse": paired_bootstrap_systems(ps_id_e["CoReNO"], ps_id_e[mname]),
                "ood_rmse": paired_bootstrap_systems(ps_ood_e["CoReNO"], ps_ood_e[mname]),
            }
            bres["bootstrap_vs_CoReNO_s13"][mname] = {
                "id_rmse": paired_bootstrap_systems(ps_id_s["CoReNO"], ps_id_s[mname]),
                "ood_rmse": paired_bootstrap_systems(ps_ood_s["CoReNO"], ps_ood_s[mname]),
            }
        out["benchmarks"][bname] = bres
        (ROOT / "results" / "icml2425_competitors_3bench_v2_report.json").write_text(json.dumps(out, indent=2))

    out["total_elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    (ROOT / "results" / "icml2425_competitors_3bench_v2_report.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== ICML 2024-2025 COMPETITORS ON 3 BENCHMARKS COMPLETE in {out['total_elapsed_min']} min ===", flush=True)


if __name__ == "__main__":
    main()
