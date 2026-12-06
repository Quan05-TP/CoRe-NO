"""STRICT VALIDATION-ONLY Phase A Gate on Server 1 RTX 5090: Official 1D Burgers (Val ONLY!).
Uses ONLY the archived v3 train/val bundle subset (never touches fresh unexposed v5.0 ICs!).
Verifies CoReNOFlux1D vs FNO-PR+MeanProj, Transolver-PR+MeanProj, DiffeoFNO-PR, Abl_GlobalScalarGate,
Abl_StateMeanProj on BOTH 64 AND 1,024-node Val RMSE & exact 1,024-node mass conservation!
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pdebench_official.run_pdebench_attribution_v32 import catalogue, select_splits, time_indices, read_labels, pack_inputs
from pdebench_official.run_pdebench_icml import crossfit, project_field, thresholds
from benchmarks.common_bench import extract_profile_regime_labels
from run_local_icml_benchmarks import _to_flat_tensors, device
from core_no.train_v5 import train_one_model_1d_v5, benchmark_inference_latency

MODELS = (
    "CoReNO",
    "Abl_GlobalScalarGate",
    "Abl_StateMeanProj",
    "Abl_wo_Warp",
    "DiffeoFNO_PriorResidual",
    "FNO_PriorResidual_MeanProj",
    "Transolver_PriorResidual_MeanProj",
    "FNO_PriorResidual",
    "Transolver_PriorResidual",
)

def main():
    data_dir = Path("/root/autodl-tmp/core_no_pdebench/data")
    rows, t, legacy = catalogue(data_dir, "burgers")
    # Small deterministic train/val subset strictly inside legacy v3 pool (NEVER touches fresh v5.0 ICs!)
    tr_rows = [r for r in rows if r.sha in legacy and r.coef > 0.005][:600]
    va_rows = [r for r in rows if r.sha in legacy and r.coef > 0.005][600:750]
    early, _ = time_indices("burgers", t)
    tr_c, _ = read_labels(tr_rows, "burgers", early, False)
    va_c, va_nat = read_labels(va_rows, "burgers", early, True)
    tr_ic = np.stack([r.initial for r in tr_rows]).astype(np.float32)
    va_ic = np.stack([r.initial for r in va_rows]).astype(np.float32)
    tr_cf = np.array([r.coef for r in tr_rows], dtype=np.float32)
    va_cf = np.array([r.coef for r in va_rows], dtype=np.float32)
    tr_ids = np.array([r.identity for r in tr_rows])
    fold, configs, full, _ = crossfit("burgers", (project_field(tr_ic, 64, "burgers"), tr_c, tr_cf, tr_ids), t, early, 64, projected=True)

    pieces = [pack_inputs("burgers", tr_ic[fold == i], t, early, tr_cf[fold == i], cfg, "coarse64") for i, cfg in enumerate(configs)]
    order = np.argsort(np.concatenate([np.flatnonzero(fold == i) for i in range(len(configs))]))
    tr_inp = {k: np.concatenate([p[k] for p in pieces])[order] for k in ("forcing_seq", "static_inv", "support_vec", "phys_grid", "phys_hyst")}
    va_inp = pack_inputs("burgers", va_ic, t, early, va_cf, full, "coarse64")

    def to_ds(inp, y):
        N, T, Z = y.shape
        osc_c, osc_s = thresholds("burgers")
        lbl = extract_profile_regime_labels(y, osc_c, osc_s)
        d = {**inp, "u_true": y, "s_query": np.broadcast_to(np.linspace(0, 1, Z, dtype=np.float32), (N, T, Z)).copy(),
             "y_query": y.astype(np.float32), "mask": np.ones((N, T, Z), dtype=np.float32), **lbl}
        return d

    tr_flat = _to_flat_tensors(to_ds(tr_inp, tr_c[:, early]), device)
    va_flat = _to_flat_tensors(to_ds(va_inp, va_c[:, early]), device)
    meta = dict(u_scale=1.0, u_shift=0.0, M_mean=2.0, M_shape=4.0, ic_channel=True,
                conserved_zero_moment=True, periodic_domain=True, periodic_endpoint_dup=True,
                use_multitask=False, use_hyst_gate=False, huber_beta=0.1, calibrate_gate=True)

    y64 = va_c[:, early]
    y1024 = va_nat
    p64 = va_inp["phys_grid"][..., 0]
    w64 = np.ones(64, dtype=np.float64) / 63.0; w64[0] *= 0.5; w64[-1] *= 0.5
    print(f"=== PHASE A S1 1D BURGERS VAL-ONLY (coarse64 -> 1024) | PurePhysics 64={np.sqrt(np.mean((p64-y64)**2)):.5f} ===", flush=True)
    sq1024 = (torch.arange(1024, device=device, dtype=torch.float32) / 1024.0).unsqueeze(0)
    for m in MODELS:
        mdl = train_one_model_1d_v5(m, meta, tr_flat, va_flat, seed=13, n_steps=800, batch_size=256, lr=1.5e-3, d=96, device=device)
        mdl.eval()
        p64_out, p1024_out = [], []
        with torch.no_grad():
            for k in range(0, va_flat["forcing_seq"].shape[0], 256):
                sl = slice(k, min(va_flat["forcing_seq"].shape[0], k + 256))
                bs = va_flat["forcing_seq"][sl].shape[0]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = mdl(va_flat["forcing_seq"][sl], va_flat["static_inv"][sl], va_flat["support_vec"][sl],
                            va_flat["phys_grid"][sl], va_flat["phys_hyst"][sl], s_query=sq1024.expand(bs, -1))
                p64_out.append(o["u_grid"].float().cpu().numpy())
                p1024_out.append(o["u_query"].float().cpu().numpy())
        u64 = np.concatenate(p64_out).reshape(y64.shape)
        u1024 = np.concatenate(p1024_out).reshape(y1024.shape)
        r64 = float(np.sqrt(np.mean((u64 - y64) ** 2)))
        r1024 = float(np.sqrt(np.mean((u1024 - y1024) ** 2)))
        m64 = float(np.mean(np.abs((u64 * w64).sum(-1) - (y64 * w64).sum(-1))))
        m1024 = float(np.mean(np.abs(u1024.mean(-1) - y1024.mean(-1))))
        ginfo = f" g={mdl.risk_coefficients.tolist()} bl={float(mdl.beta_loc.item()):.2f}" if hasattr(mdl, "risk_coefficients") else ""
        print(f"  {m:32s} | Val64={r64:.5f} Mom64={m64:.2e} | Val1024={r1024:.5f} Mom1024={m1024:.2e}{ginfo}", flush=True)

if __name__ == "__main__":
    main()
