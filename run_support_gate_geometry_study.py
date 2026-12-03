"""Evaluate alternative gate geometries on the same trained weights."""
from __future__ import annotations
import argparse
import json
from core_no import add_gate_arguments, gate_config
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_local_icml_benchmarks import _load_or_build_benchmark, _to_flat_tensors, train_one_model, predict_split_dense, device
from benchmarks import evaluate_pde_predictions


def eval_with_gate_mode(model, flat, shape_NT, mode: str, beta: float):
    sg = model.support_gate
    old_mode,old_beta,old_use = sg.mode,sg.beta.item(),model.use_support_gate
    try:
        model.use_support_gate = mode!="ones"
        sg.mode = mode
        sg.set_beta(beta)
        with torch.no_grad():
            lam = float(sg(flat["support_vec"]).mean()) if model.use_support_gate else 1.
            radius = float(sg.mahalanobis_sq(flat["support_vec"]).sqrt().mean())
        return predict_split_dense(model,flat,shape_NT),lam,radius
    finally:
        sg.mode = old_mode
        sg.set_beta(old_beta)
        model.use_support_gate = old_use


def main():
    t0 = time.time()
    cdir = ROOT / "cache"
    res_dir = ROOT / "results"
    parser = argparse.ArgumentParser()
    add_gate_arguments(parser)
    gate = gate_config(parser.parse_args())
    out = {"training_gate":gate,"protocol":"fixed weights, inference-only gate interventions"}

    configs = [
        ("SquaredGate_beta0.65", "sq", 0.65),
        ("RadiusGate_beta0.35", "radius", 0.35),
        ("RadiusGate_beta0.20", "radius", 0.20),
        ("NoSupportGate_lam1", "ones", 0.0),
    ]

    for bname in ("Bench1_ForcedConvDiff", "Bench2_TwoPhaseStefan", "Bench3_ForcedBurgers"):
        cp = cdir / f"{bname}.pt"
        if not cp.exists():
            continue
        ds = _load_or_build_benchmark(bname, None)
        meta = ds["meta"]
        meta["gate"] = gate
        tr_f = _to_flat_tensors(ds["train"], device)
        va_f = _to_flat_tensors(ds["val"], device)
        id_f = _to_flat_tensors(ds["test_id"], device)
        ood_f = _to_flat_tensors(ds["test_ood"], device)
        u_id_t, u_ood_t = ds["test_id"]["u_true"], ds["test_ood"]["u_true"]
        osc_c, osc_s, inv_c = meta["osc_collapse_thr"], meta["osc_struct_thr"], meta["inv_check"]

        # Train 3 seeds of CoReNO once, then evaluate all 4 gate geometries identically!
        models = [train_one_model("CoReNO", meta, tr_f, va_f, seed=s, n_steps=1000) for s in (13, 29, 47)]
        out[bname] = {}
        print(f"\n=== Support-Gate Geometry Study: {bname} ===", flush=True)
        for cname, mode, beta in configs:
            id_ps, ood_ps, lam_ids, lam_oods = [], [], [], []
            for mdl in models:
                pi, li, _ = eval_with_gate_mode(mdl, id_f, u_id_t.shape[:2], mode, beta)
                po, lo, do = eval_with_gate_mode(mdl, ood_f, u_ood_t.shape[:2], mode, beta)
                id_ps.append(pi); ood_ps.append(po)
                lam_ids.append(li); lam_oods.append(lo)
            mi, _ = evaluate_pde_predictions(np.mean(id_ps, axis=0), u_id_t, osc_c, osc_s, inv_c)
            mo, _ = evaluate_pde_predictions(np.mean(ood_ps, axis=0), u_ood_t, osc_c, osc_s, inv_c)
            out[bname][cname] = {
                "gate":dict(gate,support_mode=mode,support_beta=beta),
                "lam_id": round(float(np.mean(lam_ids)), 4),
                "lam_ood": round(float(np.mean(lam_oods)), 4),
                "mean_dM_ood": round(do, 3),
                "id_rmse": mi["rmse"], "id_front": mi["front_mae"], "id_colF1": mi["collapse_F1"],
                "ood_rmse": mo["rmse"], "ood_front": mo["front_mae"], "ood_colF1": mo["collapse_F1"],
            }
            print(f"  {cname:22s} | lam_id={np.mean(lam_ids):.3f} lam_ood={np.mean(lam_oods):.3f} (dM={do:.2f}) | ID RMSE={mi['rmse']:.4f} | OOD RMSE={mo['rmse']:.4f} Front={mo['front_mae']:.4f} ColF1={mo['collapse_F1']:.3f}", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    (res_dir / "support_gate_geometry_v2_report.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== SUPPORT-GATE GEOMETRY STUDY DONE in {out['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
