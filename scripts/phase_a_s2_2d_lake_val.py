"""STRICT VALIDATION-ONLY Phase A Gate on Server 2 RTX 5090 (gentle VRAM < 3GB!):
  1. Official 2D_rdb (Val split ONLY, 32x32 -> 128x128)
  2. GlobalLakeBench-13K outer0 (Val split ONLY — checking if v5.0 beats FNO-PR & TCN-PR!)
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BIG_DIR = Path("/root/autodl-tmp/lake_long_20261125")
UNI_DIR = Path("/root/autodl-tmp/thermomix_unified_13k_20261129")
for p in (ROOT, BIG_DIR / "libs", BIG_DIR, UNI_DIR / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core_no.train_v5 import train_one_model_2d_v5
from core_no import CoReNOFlux1D, make_model_v5, calibrate_risk_v5, compute_coreno_loss, interp_1d_uniform
from pdebench_official.run_pdebench_2d_v33 import load_2d_rdb, coarsen_2d, crossfit_2d_prior, solve_2d_wave_prior, build_causal_2d_inputs
from lake_benchmark_v2.common_lake_v2 import LakeV2GPUBundle, depth_to_u

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_2d_rdb_val():
    h5p = Path("/root/core_no_pdebench_2d/2D_rdb_NA_NA.h5")
    dd = load_2d_rdb(h5p)
    t_grid = dd["t_grid"]
    t_early = dd["early_ti"]
    t_vals = t_grid[t_early]
    tr_raw = dd["raw_by_role"]["train"]
    va_raw = dd["raw_by_role"]["val"]
    tr_ic = coarsen_2d(tr_raw[:, 0], 32)
    tr_y = coarsen_2d(tr_raw[:, 1:], 32)
    oof_p, _, full_cfg = crossfit_2d_prior(tr_ic, tr_y, t_vals, np.array(dd["groups"]["train"]))
    va_ic = coarsen_2d(va_raw[:, 0], 32)
    va_y32 = coarsen_2d(va_raw[:, 1:], 32)
    va_y128 = va_raw[:, 1:]
    va_p = solve_2d_wave_prior(va_ic, t_vals, *full_cfg)

    tr_in = build_causal_2d_inputs(tr_ic, oof_p, t_vals)
    va_in = build_causal_2d_inputs(va_ic, va_p, t_vals)
    def pack(inp, y):
        N, T, H, W = y.shape
        return {
            "u0_grid": torch.tensor(inp["u0"], device=device, dtype=torch.float32),
            "phys_grid": torch.tensor(inp["phys"], device=device, dtype=torch.float32),
            "static_inv": torch.tensor(inp["static"], device=device, dtype=torch.float32),
            "support_vec": torch.tensor(inp["sup"], device=device, dtype=torch.float32),
            "y_grid": torch.tensor(y.reshape(N * T, 1, H, W), device=device, dtype=torch.float32),
        }
    tr_d, va_d = pack(tr_in, tr_y), pack(va_in, va_y32)
    meta = dict(u_scale=1.0, u_shift=1.0, M_mean=2.0, M_shape=4.0, conserved_zero_moment=True, periodic_domain=False, huber_beta=0.1, calibrate_gate=True)
    print(f"\n=== PHASE A S2 2D_rdb VAL-ONLY (32->128) | PurePhysics 32={np.sqrt(np.mean((va_p-va_y32)**2)):.5f} ===", flush=True)
    models = (
        "CoReNO2D", "Abl2D_GlobalScalarGate", "Abl2D_StateMeanProj", "Abl2D_wo_Warp",
        "DiffeoFNO2D_PriorResidual", "FNO2D_PriorResidual_MeanProj", "Transolver2D_PriorResidual_MeanProj",
    )
    for m in models:
        mdl = train_one_model_2d_v5(m, meta, tr_d, va_d, seed=13, n_steps=700, batch_size=64, lr=1.5e-3, d=48, device=device)
        mdl.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = mdl(va_d["u0_grid"], va_d["phys_grid"], va_d["static_inv"], va_d["support_vec"], query_shape=(128, 128))
        u32 = o["u_grid"].float().cpu().numpy().reshape(va_y32.shape)
        u128 = o["u_query"].float().cpu().numpy().reshape(va_y128.shape)
        r32 = float(np.sqrt(np.mean((u32 - va_y32) ** 2)))
        r128 = float(np.sqrt(np.mean((u128 - va_y128) ** 2)))
        m128 = float(np.mean(np.abs(u128.mean((-2, -1)) - va_y128.mean((-2, -1)))))
        ginfo = f" g={mdl.risk_coefficients.tolist()} bl={float(mdl.beta_loc.item()):.2f}" if hasattr(mdl, "risk_coefficients") else ""
        print(f"  {m:36s} | Val32={r32:.5f} | Val128={r128:.5f} Mom128={m128:.2e}{ginfo}", flush=True)


def run_lake_outer0_val():
    import json
    from lake_benchmark_v2.nested import plan
    pde_dir = ROOT / "cache" / "nested_v3" / "outer0"
    bundle = LakeV2GPUBundle(pde_dir / "grid32.npy", pde_dir / "hyst6.npy", device=device)
    tr_mask, va_mask, _, _ = plan(bundle.bench, "outer0")
    tr_p_ids = np.flatnonzero(tr_mask[bundle.prof_gidx_np])
    va_p_ids = np.flatnonzero(va_mask[bundle.prof_gidx_np])
    tr_w = bundle.prof_sample_w[tr_p_ids]
    tr_prob = tr_w / tr_w.sum()

    print(f"\n=== PHASE A S2 LAKE outer0 VAL-ONLY (n_steps=2500, batch=1024) ===", flush=True)
    for m in ("CoReNO", "Abl_GlobalScalarGate", "Abl_StateMeanProj", "DiffeoFNO_PriorResidual", "FNO_PriorResidual", "TCN_PriorResidual", "Transolver_PriorResidual"):
        torch.manual_seed(13); np.random.seed(13); rng = np.random.default_rng(13)
        mdl = make_model_v5(
            m, forcing_ch=bundle.forcing_ch, static_dim=bundle.static_dim, support_dim=bundle.support_dim,
            phys_ch=4, hyst_dim=6, d=128, nz=32, u_scale=15.0, u_shift=12.0, M_mean=12.0, M_shape=14.0,
            dilations=(1, 2, 4, 8, 16, 32), hyst_lags=(7, 15, 30),
            has_inversion_regime=True, conserved_zero_moment=False, periodic_domain=False,
        ).to(device)
        samp = torch.tensor(rng.choice(tr_p_ids, size=min(32768, len(tr_p_ids)), replace=False), device=device)
        _, st_f, sup_f, pg_f, hy_f = bundle.fetch_batch(samp, st_dropout=0.0)
        fit_kw = dict(phys_hyst_train=hy_f)
        if isinstance(mdl, CoReNOFlux1D):
            fit_kw["prior_train"] = pg_f[..., 0]
        mdl.fit_support_and_stats(st_f, sup_f, **fit_kw)
        if hasattr(mdl, "train_residual_mse"):
            mdl.train_residual_mse.fill_(9.0)
            if hasattr(mdl, "train_flux_mse"):
                mdl.train_flux_mse.fill_(0.75)

        opt = torch.optim.AdamW(mdl.parameters(), lr=2.0e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2500, eta_min=8e-5)
        va_sub = torch.tensor(rng.choice(va_p_ids, size=min(16384, len(va_p_ids)), replace=False), device=device)
        best_val = 1e9
        best_st = None
        @torch.no_grad()
        def eval_va(profile_stats=False):
            sq, cnt, rows = 0.0, 0.0, []
            for k in range(0, len(va_sub), 1024):
                vp = va_sub[k:k+1024]
                ms, sv, spv, pg, ph = bundle.fetch_batch(vp, st_dropout=0.0)
                zp, tp, mp = bundle.z_pad_gpu[vp].float(), bundle.t_pad_gpu[vp].float(), bundle.m_pad_gpu[vp].float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ov = mdl(ms, sv, spv, pg, ph, s_query=depth_to_u(zp), quad_weights=bundle.quadrature(vp))
                pt = ov["u_query"].float().clamp(-0.2, 42.0)
                if profile_stats:
                    d2 = mdl.support_gate.mahalanobis_sq(spv).flatten()
                    rows.append(torch.stack((((pt - tp).square() * mp).sum(1), mp.sum(1), d2)))
                else:
                    sq += float((((pt - tp) ** 2) * mp).sum()); cnt += float(mp.sum())
            return torch.cat(rows, 1).cpu().numpy() if profile_stats else sq / max(cnt, 1.0)

        mdl.train()
        for step in range(1, 2501):
            if (step - 1) % 500 == 0:
                draws = rng.choice(tr_p_ids, size=(min(500, 2501 - step), 1024), replace=True, p=tr_prob)
                draws_gpu = torch.tensor(draws, device=device, dtype=torch.long)
            bp = draws_gpu[(step - 1) % 500]
            ms, sv, spv, pg, ph = bundle.fetch_batch(bp, st_dropout=0.1)
            zp, tp, mp = bundle.z_pad_gpu[bp].float(), bundle.t_pad_gpu[bp].float(), bundle.m_pad_gpu[bp].float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ov = mdl(ms, sv, spv, pg, ph, s_query=depth_to_u(zp), quad_weights=bundle.quadrature(bp))
                loss = compute_coreno_loss(
                    ov, depth_to_u(zp), tp, mp,
                    lbl_valid=bundle.lbl_valid_gpu[bp], lbl_struct=bundle.lbl_strat_gpu[bp],
                    lbl_collapse=bundle.lbl_iso_gpu[bp], lbl_inv=bundle.lbl_inv_gpu[bp],
                    lbl_trans=bundle.lbl_turn_gpu[bp], lbl_front_s=bundle.lbl_zth_u_gpu[bp],
                    use_multitask=True, huber_beta=1.0,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step(); sched.step()
            if step % 500 == 0:
                mdl.eval()
                vr = float(np.sqrt(eval_va()))
                if vr < best_val:
                    best_val = vr
                    best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                mdl.train()
        mdl.load_state_dict({k: v.to(device) for k, v in best_st.items()}); mdl.eval()
        cal_rmse = best_val
        ginfo = ""
        if isinstance(mdl, CoReNOFlux1D):
            rep = calibrate_risk_v5(mdl, lambda: eval_va(profile_stats=True), tau_mults=(0.88, 1.0))
            cal_rmse = float(np.sqrt(rep["validation_mse_after"]))
            ginfo = f" | cal={cal_rmse:.4f} g={rep['gamma_after']} bl={rep['beta_loc_after']} tm={rep['tau_mult_after']}"
        print(f"  {m:28s} | outer0 Val RMSE={best_val:.4f}{ginfo}", flush=True)

if __name__ == "__main__":
    run_2d_rdb_val()
    run_lake_outer0_val()
