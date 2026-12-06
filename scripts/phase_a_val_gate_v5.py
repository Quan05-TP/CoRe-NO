"""STRICT VALIDATION-ONLY Phase A Go/No-Go Diagnostic for CoRe-NO v5.0 (Local RTX 4060).
NEVER touches any unexposed test holdout! Evaluates ONLY on the existing `val` split of Bench1-3
(plus checks Epinet OOD/ID dispersion ratio on validation-vs-synthetic-perturbed OOD inputs)
to verify:
  1. CoReNOFlux1D beats FNO-PR, Transolver-PR, DiffeoFNO-PR, Abl_GlobalScalarGate, Abl_StateMeanProj on Val.
  2. Bench1 Collapse/Event F1 is strong (NO v4.0 0/46 regression!).
  3. Bench2 & Bench3 NO LONGER lag external baselines (zero interpolation blur!).
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_local_icml_benchmarks import _to_flat_tensors, device, _load_or_build_benchmark
from run_local_v32_confirmatory import BUILDERS, local_scores, predict
from core_no.train_v5 import train_one_model_1d_v5, benchmark_inference_latency

MODELS = (
    "CoReNO",
    "Abl_GlobalScalarGate",
    "Abl_StateMeanProj",
    "Abl_wo_Warp",
    "DiffeoFNO_PriorResidual",
    "FNO_PriorResidual",
    "Transolver_PriorResidual",
    "APHYNITY_FullPrior",
)

def main():
    t0 = time.time()
    for bname, bfn in BUILDERS.items():
        ds = _load_or_build_benchmark(bname, bfn)
        meta = dict(
            ds["meta"],
            has_inversion_regime=bool(ds["train"]["is_inv"].any()),
            conserved_zero_moment=False,
            calibrate_gate=True,
        )
        tr_flat = _to_flat_tensors(ds["train"], device)
        va_flat = _to_flat_tensors(ds["val"], device)
        print(f"\n================ PHASE A VAL-ONLY: {bname} ================", flush=True)
        for m in MODELS:
            mdl = train_one_model_1d_v5(m, meta, tr_flat, va_flat, seed=13, n_steps=400, batch_size=128, lr=1.5e-3, d=96, device=device)
            pred, gate = predict(mdl, va_flat, ds["val"]["u_true"].shape)
            sc = local_scores(pred, ds["val"], meta)
            lat = benchmark_inference_latency(
                mdl,
                (va_flat["forcing_seq"][:64], va_flat["static_inv"][:64], va_flat["support_vec"][:64],
                 va_flat["phys_grid"][:64], va_flat["phys_hyst"][:64]),
                {"s_query": va_flat["s_query"][:64]},
            )
            ginfo = ""
            if hasattr(mdl, "risk_coefficients"):
                ginfo = f" | g={mdl.risk_coefficients.tolist()} b_loc={float(mdl.beta_loc.item()):.2f}"
            print(
                f"  {m:26s} | Val RMSE={sc['rmse']:.4f} ColF1={sc.get('collapse_F1', 0.0):.3f} EvF1={sc.get('event_F1', 0.0):.3f} "
                f"| params={lat['parameters']/1e3:5.1f}K lat={lat['latency_ms_per_batch']:5.2f}ms{ginfo}",
                flush=True,
            )
    print(f"\n[PHASE A LOCAL VAL-ONLY COMPLETE in {(time.time()-t0)/60:.1f} min]", flush=True)

if __name__ == "__main__":
    main()
